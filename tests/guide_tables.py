"""Read a guide's failure and field tables and classify what its modules produce.

A guide that quotes a message an operator will read has to be held against the code that produces
it, or the quote outlives every rewording of the message. Both route guides tabulate a failure the
same way - a quoted message, the module behind it, and the fix - and the useful checks are the same
three: the module still produces that text, it produces it the way the table claims, and, where a
table covers a module completely, no rejection the route can reach in that module is missing a row.
Reading a table and classifying a module therefore live here, and each guide applies them to its
own sections.

A guide that tabulates the fields of a receipt is held the same way, in both directions: a field no
row lists is undocumented, and a row listing a field nothing writes is stale. What a receipt
carries cannot be read off any one record, because a record rewritten when the work it describes
ends carries different keys depending on how that ended, so the writer is read off the statements
that build it and a table is held against that union.

A guide that tabulates the phases a route opens is held the same two ways, against the `phase(...)`
calls that open them: a phase no row names leaves an operator with no budget to read when it is
what cut a run short, and a row naming a phase nothing opens, or the wrong deadline for one, sends
that operator to a timeout the route cannot reach. A label is rendered from the call rather than
matched as a literal, because a route opening one phase per branch builds the label out of the
branch it is running. A helper that takes its label as a parameter is reported as opening a phase
no reading of its own module can name: what the receipt carries is whatever a caller passed, so a
guide is owed a row by the call sites, and the modules of a route are read for calls reaching such
a helper rather than the phase being quietly left out of the reading.

How long a phase really has is its own budget cut down by every deadline above it, so what one
phase sits inside is read as well and a table stating it is held at that too. Syntax alone does not
say it - a route opens a phase around a call and opens the next one two functions deeper - so the
chain of a label is read by walking the calls one entry point makes and carrying the phases open at
each. A cleanup phase roots a chain of its own, as it does at run time, and a label reached under
two different chains is refused: its deadline would depend on who called it, and no row could state
it.

A guide that names a phase in a sentence instead of tabulating it is held against the same calls,
because the sentence is about a label an operator reads off a receipt and a renamed phase leaves it
stale with no row of any table to go red. Only what the prose calls a phase is read that way: a
quoted token carries no claim by itself, and reading every token of a section as a label would hold
a field name or a status to the phases a route opens. The phases of several modules are grouped by
label for that reading, since a sentence of a guide the whole tree shares may name a phase of any
route.

A row quotes in its first column only as much of a message as will stay stable, and then writes the
whole thing out in the sentence beside it with a placeholder where the message interpolates a value.
That spelling is what an operator matches a log line against, and the quote in the first column goes
on matching while the rest of the message is reworded around it, so it is held against the module
too: the texts that module builds are read as shapes - the pieces it spells out, with a gap wherever
it interpolates - and one of them has to spell the whole token out. A guide may be more concrete
than a shape where the message interpolates a value, since that is the value an operator will have
in hand, but may not differ from it where the message is fixed. A sentence that marks a piece of a
text instead - the prefix a line carries, the line itself - states only that the module builds that
piece, and is held to exactly that.

A row also tells an operator which file to open, and a name no run writes any more is worse than no
name at all: someone reading it cannot tell an artifact the run never produced from one they failed
to find. The files and directories a fix quotes are therefore held against the names the route still
writes, read path segment by path segment off the literals and f-strings of the modules that can put
a name in a run's tree. A segment is matched the way a message is matched against a shape, with the
run's own values - a rank, a branch, a tag - standing in the gaps, so a guide writes a placeholder
there and is held to the text around it. Two modules often name one file between them, because the
delivery helpers append the extension to a tag a driver chose, so a name is also read as a stem one
of them spells plus text another appends - an extension and nothing else, or the tail of a message
would compose a name, and a stem a module assembled out of parts, since a module spells many a bare
word that names nothing and every one of them would otherwise answer for a file of that name under
each extension some helper appends. Which modules may answer is passed in by the guide being held,
since a name resolved against the whole repository would let a tool or a fixture stand in for the
run.

The sentences of the same guide name those files too - where a receipt lands, which log an engine's
own output goes to - and there not even a stale row is left behind when the code renames one. Prose
is therefore read more narrowly than a fix: a sentence also quotes the engine tree inside an image,
the run root the harness creates, and the task tree a candidate packs a submission from, none of
which a route writes. What is read is a file of a kind a run leaves behind, or a directory, named
where the run puts it - absolute, or spelling a segment only the run can fill in, or, being a file,
standing alone under the name its receipt carries. A relative path of two segments or more names a
tree the guide is describing rather than a place in a run, and a directory of the repository stays
out as it does everywhere else, including where a guide writes a placeholder for the task inside it.
A name standing alone is a run's only while the checkout publishes no file of that name: a page
quoting the `launch.sh` a task ships with no path around it is naming a file the repository itself
publishes, and asking a route for a writer of it would report a sentence that is right. The index
is consulted by name alone, so a record the harness leaves whose name a file of the tree happens to
share is left unread as well - under-reporting a name rather than reporting a correct sentence,
which is the direction every reading here is written to fail in.

The same fix names the key an operator has to look at - the setting a run was refused over, the
value a field has to carry - and a bare word is the last quote of that sentence nothing holds: it
has no path, no case and no extension to tell it apart from prose, so each of the readings above
passes it over, and a renamed key leaves the sentence sending someone to a setting that no longer
exists. Such a word is held against the module the row credits, read as every word that module
still spells - in the texts it builds, in the attributes and keys it reads, in the names it binds
and the parameters it takes. The spelling is what is read rather than any one statement, because
the claim a fix makes is that the module still works in terms of that word and not that it writes
it in one place; a module refusing a whole family of keys by their shared prefix answers for every
member, since that is what it really spells. A row crediting the module that raises a message is
right to credit it even where the key belongs to another module of the route, so those are
registered by hand, with the owner and the reason, and the register is held in both directions: an
entry whose key has come home to the row's own module is reported rather than left standing.

Coverage is read by specificity rather than by bare containment, because a row quotes only the
fixed part of a message: a short quote also matches the longer message of a different rejection,
which would let the row covering it stand in for a rejection that has no row of its own. It is
also read per route rather than per module, because a helper both routes share rejects more than
either one can run: the rejections a guide owes rows for are the ones its own verifier reaches. A
module a route starts as a command of its own is entered through the name its `__main__` guard
calls, together with the helpers it selects out of a table instead of calling by name. A verifier a
harness runs is entered through neither: the harness holds an instance of the class a contract names
and runs the base class's own entry point, so the route enters it at the hooks that base calls on
`self`, and the rest of the class is reached from there through `self` as well.
Specificity decides which row a rejection belongs to, not whether the quote says anything, so the
quote is held against the texts of the whole module as well: a piece several branches build names
the rejection it was credited with only because longer rows claimed the rest. The notes a module
hands a caller to raise are read by specificity for the same reason, because a row quoting one is
credited with no rejection and would otherwise be exempted from every reading by any piece of a
note it happens to sit inside.

Coverage says a row still names something the module builds; it does not say anything still arrives
there. A guard tightened upstream, a branch that returns early, a mutation refused a step sooner -
any of these leaves a table promising a fix for a sentence nothing reaches, with every reading
above still green. The cases of a suite are read for that: what each one holds a refusal to, and
the name pytest runs it under, which is the id a table of defects declares for the row carrying the
sentence or the function itself where no table parameterizes it. The name is the point. A failure
driven only from a row numbered by position cannot be cited by a row, by a review of the module, or
by whoever reworks it next, so a sentence carried under no name counts as none, and is reported as
such rather than as undriven. What a case holds is read at the expectation driving it, in what it
asserts about the message it caught, and - where the suite catches a family of refusals in one
place - off the helper that hands the refusal back, in both dialects this suite is written in. It
is read nowhere else: a fixture key or a planted value that happens to read as a piece of a message
would stand in for a sentence no case ever asserted.

Crediting reads one module at a time, and a sentence names a refusal by containment, so neither
half says that the module being read is the one a case reached: two tools refusing a path an
operator typed with one sentence are told apart by nothing any case can hold, and a message
interpolating a value at either end leaves a stem short enough for a longer sentence of some other
tool to carry. The modules these readings hold, and the suites each of them is credited from, are
therefore also read together - off the calls the suites themselves make rather than off a list kept
by hand - and a sentence naming the refusals of several modules credited from the suite holding it
is reported. That sentence is where the hazard turns into a wrong reading: the reading of either
module passes on a case that may have driven the other, and a tool nothing drove reads as covered.
Two tools sharing a stem that no shared suite reaches cost nothing and are left alone; once one
sentence reaches both, either it says which tool spoke, or one of the tools is reworded until it
can.

A tool that hands a reviewer a report instead of raising refuses the same way, and its refusal is a
row of that report: a check filed under a name, at a status, with the sentence a reviewer reads
beside it. The failing status is the one that asks for something to be done, so it is the one read
here, and the cases of a suite are held to it as they are held to a rejection - every failure the
tool can file is driven by a named case, under the name a row of a guide or a review of the module
would cite. A name composed out of the quantity being reconciled is read through the values the loop
carries, because a verdict a reviewer meets under a rendered name is still a verdict owed a case.

Driving is read at the name, and what a case asserts about the sentence filed beside it is read as
well, because one name is often filed by several branches: a case asserting only that the check
failed drove whichever branch its record reached and says nothing about the rest, so a branch whose
sentence no case tells apart from the sentences its siblings file is reported rather than left to
pass on the strength of a sibling's case.

A tool too large for one pass over a checkout reports in groups, and neither of those readings
reaches it: its findings are sentences appended to a list, so there is no statement for a case to
name and no row filed at a status, and the sentences are assembled out of pieces too short to hold
a case to anyway. The group is the unit there - it is what an operator runs by name, what a guide
tabulates, and what a reviewer is handed a count of - so what the suite is held to is that every
registered group has a named case driving it to report at least one real problem, read through the
helpers the suite shares and at what a case asserts a report carries rather than at any call to a
check. The table registering the groups is read in both directions for the same reason a guide's
table is: a check no entry selects and no selected check reaches is one the tool never runs.
"""
from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
import inspect
from pathlib import Path, PurePosixPath
import re

from scripts.release.check_repo_health import Repo

ROOT = Path(__file__).resolve().parents[1]
BACKTICKED = re.compile(r"`([^`]+)`")
RULE_CELL = re.compile(r"^:?-+:?$")
SECONDS = re.compile(r"\b\d+\b")
# A fenced block of a guide: a command an operator runs or a record they read, quoted whole. It is
# dropped before the sentences of a guide are read, because the tokens inside it are the text of
# something else - a shell line, a JSON document - rather than what the guide says in its own voice.
FENCED = re.compile(r"^```.*?^```", re.DOTALL | re.MULTILINE)
# How a row names the phase its own phase sits inside: as the phase it takes its deadline from, or
# as the phase it is nested in. A phase inherits the deadline of the one it is nested in, so the two
# spellings state the same relation and a row may use whichever reads better where it puts it.
# A label is read quoted or bare, because a row naming where its deadline comes from reads as prose
# - "the enclosing verifier phase" - while one naming a nesting quotes the label a receipt carries.
NESTED_IN = re.compile(r"(?:nested in|the enclosing) (?:the )?`?([^`\s]+)`?(?: phase)?",
                       re.IGNORECASE)
# How prose names a phase rather than tabulating it: the label quoted, followed by the word it is
# being called. Only a token the sentence itself calls a phase is read, because every other quoted
# token of such a section names a field, a status, or a file.
NAMED_PHASE = re.compile(r"`([^`]+)` phase\b")
# How a sentence marks a piece of a text rather than the whole of one: the prefix a line carries, or
# the line itself. Such a token claims only that the module builds that piece, which is all an
# operator needs to grep for it, so it is read apart from a token spelling a whole message out.
MARKED_PIECE = re.compile(r"prefix(?:ed)?\s+`([^`]+)`|`([^`]+)`\s+line\b")
# A figure a table states while explaining how a budget is arrived at: a run of digits standing on
# its own. A digit glued into a name is part of that name rather than a count - the rank of `Rank-0`,
# the width of `FP8` - and a count written as a word is left unread, because a sentence counting
# something other than seconds would otherwise be read as part of a deadline.
FIGURE = re.compile(r"(?<![\w.-])\d+(?![\w-])")
# The calls that combine numbers handed to them instead of deciding one of their own. A budget built
# with one of these is read through its arguments, because the figures a guide explains a derivation
# with are the ones written at the call site and not inside the builtin.
COMBINING_CALLS = frozenset({"abs", "ceil", "float", "floor", "int", "max", "min", "round", "sum"})
# The extensions a guide's artifact names carry: what a run leaves beside a trial or inside a job
# for an operator to open. Stating them is what keeps this reading to artifacts, since a token with
# any other extension names something that has a reading of its own - a module of the repository is
# held by the column crediting it, a compiled contract by the build check.
ARTIFACT_SUFFIX = (".json", ".jsonl", ".log", ".mp4", ".pid", ".rc", ".sh", ".tar.gz", ".txt")
# What may stand where a module interpolates a value into a name: the placeholder a guide writes for
# what only the run knows, or the concrete value an operator is holding, which for these names is a
# number - a rank, an attempt. Letting anything stand there would let a name led by a gap match
# whatever file an operator was sent to read, which is the one way this reading could pass vacuously.
STANDS_IN = r"(?:<[^>]*>|\d+)"
# A path segment that is nothing but a placeholder: the trial directory, the branch, the profile.
# The run names it after something no module spells, so it carries no claim for this reading.
PLACEHOLDER = re.compile(r"<[^>]*>")
# What may be read as text one module appends to a name another chose: an extension chain. The
# delivery helpers turn a driver's tag into `{tag}.log` and `{tag}.rc`, so a guide naming either
# file names a composition of two modules; reading any text that follows a gap the same way would
# compose a name out of the tail of a message instead.
APPENDED_TEXT = re.compile(r"(?:\.\w+)+")
# What makes a spelled piece a name rather than a separator. A segment spelling only punctuation
# around a gap - `-`, `.` - would name whatever it was compared against.
A_NAME = re.compile(r"\w")
# What joins the parts of a name a run assembles: the separators a tag is built out of. A segment
# carrying one of these, or a gap, was put together from parts, which is what a module spelling it
# has to have done before text another module appends may be read as extending it.
JOINERS = ("-", "_", ".")
# A bare word a fix quotes: the key of a contract block or of a receipt, the value such a key is
# set to, the parameter a helper takes it under. Lower-case and undotted is how this repository
# spells every one of them, and it is also what tells such a token from the quotes beside it, each
# of which has a reading of its own - a dotted name is a field path, an upper-case one a module
# constant or an environment variable, a suffixed one an artifact, and a hyphenated one a record.
# Only a literal that is nothing but such a word is read as a module spelling one: a word cut out of
# a longer literal is a word of a sentence, of a path or of a command line, and crediting those would
# let the prose a module happens to write answer for a key nothing of it reads.
A_WORD = re.compile(r"[a-z][a-z0-9_]*")
# How a module names a whole family of keys instead of one: by the prefix they share. The training
# compiler refuses every resource override at once against the literal `override_`, so a guide
# naming two members of that family names what the module really spells. Only a literal that is
# nothing but such a prefix is read this way: a prefix cut out of a longer literal would let any
# key answer for every key sharing its first word, which passes vacuously.
A_FAMILY = re.compile(r"[a-z][a-z0-9_]*_")
# How a module runs a program instead of naming one: it hands a line to the sandbox it drives or to
# a child of its own. Every such call in this checkout spells the runner as an attribute - of the
# environment, of `subprocess`, of the event loop - which is also what tells it from a local helper
# or from Python's own `exec` carrying the same spelling, so only an attribute call is read, and only
# its first argument: that is the line being run, while a program named anywhere else in the module
# is one being explained.
RUNS_A_LINE = frozenset({
    "call", "check_call", "check_output", "create_subprocess_exec", "create_subprocess_shell",
    "exec", "Popen", "run",
})
# What stands in a line wherever it interpolates a value: a character no shell word can carry, so a
# program whose name is itself assembled is read as no program rather than as the part spelled
# around the gap.
A_GAP = "\x00"
# What a shell line spends on its own control flow. These words stand where a program does and run
# nothing, so crediting them would let a module that only wrote a conditional answer for a program.
SHELL_CONTROL = frozenset({
    "case", "do", "done", "elif", "else", "esac", "fi", "for", "function", "if", "in", "then",
    "until", "while",
})
# Where in such a line the program being run is spelled: at the start of it, or just after an operator
# that ends the command before it. A word anywhere else is an argument, a flag, or the value of one -
# including the program a conditional or a loop introduces directly, which is read as none, since a
# word is credited here only where a shell would have finished the command before it. The word has to
# stand alone as well: one continuing into a path, a suffix, an interpolation or an `=` is a file, a
# longer program name, or a variable being assigned rather than a program being run.
RUNS_A_PROGRAM = re.compile(rf"(?:^|&&|\|\||[;|(\n])\s*([a-z][a-z0-9_]*)(?![-\w.=/{A_GAP}])")


# How a case of a test suite holds the message of the refusal it drove. The suite is written in two
# dialects and both are read: `pytest.raises` names the pattern it matches at a keyword, while
# `assertRaisesRegex` hands the same pattern over as its second argument, and a plain `assertRaises`
# carries no pattern at all - a case using it asserts the message afterwards, off the attribute the
# context manager bound the exception to.
MATCHED_AT = "match"
MATCHED_POSITIONALLY = "assertRaisesRegex"
CATCHES = frozenset({"raises", "assertRaises", MATCHED_POSITIONALLY})
CAUGHT = frozenset({"value", "exception"})
# The assertions that compare a caught message with the sentence a case holds. Only these two are
# read: `assertNotIn` states a sentence the message must *not* carry, and an assertion about a
# prefix or about the truth of something holds no sentence a refusal could be credited to.
ASSERTED_BY = frozenset({"assertEqual", "assertIn"})
# The comparisons a case states a sentence is carried by, written where the dialect of the suite
# asserts with a bare comparison rather than with a method. Only these are read, for the reading
# `assertNotIn` is left out of `ASSERTED_BY` for: a case asserting that a sentence is *absent*
# passes precisely while the refusal naming it reaches nobody, so crediting it would report that
# refusal as driven by a case which is red only once something does reach it.
HOLDS_A_SENTENCE = (ast.In, ast.Eq)
# How a case holds a refusal that never reaches it as an exception. A launcher hands its own refusal
# to the command-line framework, which prints it and exits the process, and an entry point driven as
# a child reports every refusal on the error stream of that child: either way the sentence is written
# in the case, and the case is still what has a name, but nothing the case caught carries it. Both
# streams are read, because a tool may announce a refusal on the stream it reports progress on.
REPORTED = frozenset({"stderr", "stdout"})
# What a `match=` pattern spends on the shape of a message rather than on its text. A run of literal
# text ends at each of these, because what follows is matched by position or by repetition and is
# not text the message has to carry.
METACHARACTER = frozenset(".^$*+?{}[]|()")
# How a case spells a pattern that spends nothing on shape at all: every character of the argument
# is one the message must carry. A case holding a whole rendered sentence writes it this way, so the
# argument is read as text rather than cut at the parentheses the sentence itself contains.
ESCAPED_BY = ("re", "escape")
# How a table declares the name pytest reports each of its rows under.
DECLARED_IDS = "ids"
# What pytest reports a case under when a table parameterizes it without declaring ids: the name of
# the argument and the position of the row. A reference to one of those is a reference to whatever
# currently sits at that index, so a sentence held only there is held under no name at all.
A_CASE = "test_"
# How a suite says which module the refusals it drives are held against: it calls the reading on the
# rejections of that module. Both names are part of the judgement - a call to the crediting reading
# alone says nothing about which of its arguments is a module - and a suite holding several modules
# spells the module as the parameter of the table driving the case, so all three spellings are read.
HELD_BY = "driven"
HELD_OVER = "rejections"
# How the same call says which suites those refusals are credited from: it is handed the named cases
# of one suite, or of several where a tool refuses from an entry point another suite drives.
CREDITED_TO = "named_cases"


# How a tool that reviews a record publishes its verdicts: one call per check, filing a name, the
# status it reached, and the sentence a reviewer reads beside it. Only the failing status makes a
# verdict one a guide sends a reviewer to; the other two are what the same check reports when it
# passed or when the result carried nothing for it to reconcile.
FILED_BY = "_check"
FAILED_STATUS = "FAILED"
STATUS_NAMES = ("OK", FAILED_STATUS, "SKIPPED")
# What a case wraps a list of filed failures in before comparing it, since the order they were filed
# in is not what it asserts. The wrapper is read off before the call under it is recognized.
SORTED_BY = frozenset({"sorted", "set", "list", "tuple", "frozenset"})
# How a tool that reports in groups names the entry point of each: one function per group, selected
# out of a table an operator names a group by. The prefix is what lets that table be read in both
# directions - a function named this way and selected by nothing is a check the tool never runs -
# and it is read nowhere else, since the groups themselves come off the table rather than off a name.
A_CHECK = "check_"


# How a method reaches the rest of its own class, and therefore the only name a call can resolve to
# a method by. A call through anything else - an instance a caller holds, a module object - states
# the name alone, which is read against the module-level functions as it always was.
SELF = "self"

# How a base class a harness runs declares the names it enters a subclass of itself through, and
# the decorator saying a subclass has to answer one. The declaration is what a per-route reading of
# such a subclass rests on: the calls the base makes on `self` reach its own steps as well as its
# hooks, and nothing in a call says which of the two it is.
HOOKS = "SUBCLASS_HOOKS"
ABSTRACT = "abstractmethod"


# The annotations a function uses to promise a container of failure texts to its caller.
STRING_CONTAINERS = frozenset({
    "list", "tuple", "set", "frozenset", "Sequence", "Collection", "Iterable", "Iterator",
    "Generator", "AsyncIterable", "AsyncIterator",
})


def string_literals(node: ast.AST) -> list[str]:
    """Return every string literal under one node, including the pieces of an f-string."""
    return [child.value for child in ast.walk(node)
            if isinstance(child, ast.Constant) and isinstance(child.value, str)]


def parsed(module: str) -> ast.Module:
    """Parse one module, named by its repository path or, for a test fixture, by absolute path."""
    path = Path(module)
    return ast.parse((path if path.is_absolute() else ROOT / path).read_text())


def stated_name(node: ast.AST) -> str | None:
    """Return the name one annotation node states, bare, dotted, or the literal `None`."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Constant) and node.value is None:
        return "None"
    return None


def promises_strings(annotation: ast.AST | None) -> bool:
    """Say whether a signature promises a container of strings, which is how a breach is collected.

    A container anywhere in the annotation counts, because a contract check usually hands its
    failures back beside a measurement - `tuple[list[str], int | None]` - and the failures are
    the list; a mapping keyed by strings is not one, because its keys name data, not failures.
    """
    for node in ast.walk(annotation) if annotation is not None else ():
        if not isinstance(node, ast.Subscript) or stated_name(node.value) not in STRING_CONTAINERS:
            continue
        stated = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        if any(stated_name(item) == "str" for item in stated):
            return True
    return False


def promises_note(annotation: ast.AST | None) -> bool:
    """Say whether a signature promises a string, which is the only way a note reaches its caller."""
    stated: set[str | None] = set()
    pending = [annotation] if annotation is not None else []
    while pending:
        node = pending.pop()
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            pending.extend([node.left, node.right])
        elif isinstance(node, ast.Subscript) and stated_name(node.value) == "Optional":
            pending.append(node.slice)
        else:
            stated.add(stated_name(node))
    return stated <= {"str", "None"} and "str" in stated


def handed_value(node: ast.AST, promise: ast.AST | None) -> ast.AST | None:
    """Return the expression one statement hands to a caller, or None if it hands nothing."""
    if isinstance(node, (ast.Return, ast.Yield, ast.YieldFrom, ast.AugAssign)):
        return node.value
    if isinstance(node, (ast.Assign, ast.AnnAssign)) and promises_strings(promise):
        # A text bound to a local inside a function that promises a container of failures leaves
        # that function in it, so the promise classifies it exactly as a text handed back directly.
        return node.value
    return None


@dataclass(frozen=True)
class Built:
    """One text a module builds for an operator, as the pieces one statement assembles it from.

    A text built around a measurement reaches the parser in pieces, so whether a row of a guide
    covers it is a question about the whole statement rather than about any one literal, and the
    piece a row matched is what says how specifically that row named it. A rejection and a note
    a caller raises are both read this way, because a guide quotes a piece of either one.
    """

    texts: tuple[str, ...]

    def matched_texts(self, message: str) -> tuple[str, ...]:
        """Return the pieces of this text that one quoted message of a guide names."""
        return tuple(text for text in self.texts if message in text)

    def quoted_by(self, message: str) -> bool:
        """Say whether one quoted message of a guide names this text at all."""
        return bool(self.matched_texts(message))


@dataclass(frozen=True)
class Note(Built):
    """One text a module hands a caller to interpolate into a message the caller raises.

    A note reaches an operator inside someone else's exception - an absent log tail is read in the
    message of whoever went looking for it - so a guide tabulates it beside the rejections of the
    module that builds it, and the row quoting it is credited with no rejection of its own. Keeping
    the pieces grouped by the statement that builds them is what tells the row quoting the stem of
    a note from a row quoting its joiner, or a second row quoting another piece of a note the first
    one already explains.
    """


@dataclass(frozen=True)
class Handed:
    """The texts one module hands back to a caller, grouped by how each reaches an operator."""

    notes: tuple[Note, ...] = ()
    recorded: tuple[str, ...] = ()
    unattributed: tuple[str, ...] = ()

    def note_texts(self) -> tuple[str, ...]:
        """Return every piece of every note, for a reading that only asks what the module builds."""
        return tuple(text for note in self.notes for text in note.texts)


def returned_texts(module: str) -> Handed:
    """Classify the literals one module hands back to a caller instead of raising them.

    A guide tabulates the shapes separately, so they are told apart by what a function promises
    rather than by the shape of one statement. A text is **recorded** when it enters a failure
    list: appended, extended, added with `+=`, handed back inside a list, or handed back by a
    function whose signature promises a container of strings - which also covers a text bound to
    a local first. It reaches the operator through a key of a complete score record. A text is a
    **note** only when the function handing it back promises a string, which a caller interpolates
    into its own raised message, so it still reaches the operator as an exception; the pieces of
    one note stay grouped by the statement that builds them, so a guide row can be credited with
    the note it stands for rather than with any piece it sits inside. Every other text a function
    hands back is **unattributed**: the keys of a returned payload and a module that collects its
    failures in some third shape both land there, and a guide row that quotes one is reported as
    unplaced instead of passing as a note because no other rule claimed it.
    """
    notes: list[Note] = []
    recorded: list[str] = []
    unattributed: list[str] = []

    def classify(node: ast.AST, promise: ast.AST | None) -> None:
        own = node.returns if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else promise
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Raise):
                continue  # `raised_texts` reads these; a raise is never handed back.
            if (isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute)
                    and child.func.attr in ("append", "extend")):
                recorded.extend(string_literals(child))
                continue
            handed = handed_value(child, own)
            if handed is None:
                classify(child, own)
                continue
            collected = any(isinstance(item, (ast.List, ast.ListComp)) for item in ast.walk(handed))
            literals = string_literals(handed)
            if collected or promises_strings(own):
                recorded.extend(literals)
            elif promises_note(own):
                notes.append(Note(tuple(literals)))
            else:
                unattributed.extend(literals)

    classify(parsed(module), None)
    # A statement that hands back only an interpolation - the note another helper rendered - builds
    # no text of its own, so it is not a note a row could quote.
    return Handed(tuple(note for note in notes if note.texts),
                  tuple(recorded), tuple(unattributed))


@dataclass(frozen=True)
class Rejection(Built):
    """One `raise` statement of a module: the pieces of its message, and the exception it builds.

    The exception named is how a module that rejects two different kinds of thing tells them apart:
    the run it was asked to watch, which an operator reads a guide about, and a call its own caller
    got wrong, which no row of a guide can help with. A re-raise of an exception already bound to a
    name builds neither - its text was built where it was constructed - so it names no exception.
    """

    exception: str | None


def message_literals(statement: ast.Raise) -> list[str]:
    """Return the text one `raise` spells in the message it builds, in the order it is written.

    A literal a further call under the exception takes as an argument is text that call consumes,
    not text the message carries: the key a value is read back under, a word of the command line a
    launcher hands the process it starts, the fallback a lookup substitutes for a missing field. The
    text such a call is made *on* is read, because that is text it weaves into what it hands back -
    the separator a joiner puts between the parts reaches an operator, and the template a formatter
    fills is the message. What the exception itself is constructed out of is read for the same
    reason, so the sentence of every refusal that spells one is still read whole.

    A statement whose whole argument is a call therefore spells no message of its own, which is how
    it already reads at run time: what it carries is the value that call returned, built wherever
    that call built it.
    """
    consumed: set[int] = set()

    def descend(node: ast.AST, nested: bool) -> None:
        if nested:
            consumed.add(id(node))
        inner = nested or (isinstance(node, ast.Call) and node is not statement.exc)
        for child in ast.iter_child_nodes(node):
            called = isinstance(node, ast.Call) and child is node.func
            descend(child, nested if called else inner)

    descend(statement, False)
    return [node.value for node in ast.walk(statement)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
            and id(node) not in consumed]


def rejections_in(node: ast.AST) -> list[Rejection]:
    """Return one record per `raise` statement under one node, in the order the parser reads them."""
    found: list[Rejection] = []
    for child in ast.walk(node):
        if not isinstance(child, ast.Raise):
            continue
        built = stated_name(child.exc.func) if isinstance(child.exc, ast.Call) else None
        found.append(Rejection(texts=tuple(message_literals(child)), exception=built))
    return found


def rejections(module: str) -> list[Rejection]:
    """Return one record per `raise` statement of one module."""
    return rejections_in(parsed(module))


@dataclass(frozen=True)
class Coverage:
    """How the rows of one failure table divide the rejections of one module between them.

    A row is credited with the texts of every rejection it names more specifically than any other
    row of the same table, which leaves three readings. A row credited with more than one spelling
    of a message stands for failures that are written differently, so the fix it states can explain
    at most one of them and the rest have no row of their own - the hole a short quote opens,
    because `probe failed:` is a piece of `Ray status probe failed:`, a transport failure of another
    branch. A row credited with nothing is one a more specific row already explains, unless it is
    the row that most specifically names a note the module hands back rather than a rejection of
    its own, which `unexplained` reads by crediting the notes the same way.

    The third reading holds the quote itself. A row credited with a piece that rejections it does
    not stand for build as well names none of them in particular: it was left with its rejection by
    elimination, because longer rows claimed the others, and an operator who meets one of those
    other failures reads the piece in the message in front of them and a fix written for a
    different branch. Shortening a quote that far - from the stem of one message down to the rank
    label or the joiner every branch of the module shares - keeps it neither conflated nor
    shadowed, which is why the quote is read against the texts of the whole module and not only
    against the rejection it won.

    Two branches raising one text are a different matter: they spell the message the same way, so
    an operator reads one failure and one fix, and the single row covering both is credited with
    that one spelling, which no rejection outside the two builds.
    """

    named: dict[str, tuple[str, ...]]
    unnamed: tuple[Built, ...]
    # Every text the reading was measured over, and which row each one was credited to, so a quote
    # can be read back against the texts of the rejections it does not stand for.
    read: tuple[Built, ...] = ()
    credited: tuple[tuple[str, Built], ...] = ()

    def conflated(self) -> dict[str, tuple[str, ...]]:
        """Return the rows credited with more than one spelling of a message."""
        return {message: texts for message, texts in self.named.items() if len(texts) > 1}

    def shadowed(self) -> tuple[str, ...]:
        """Return the rows credited with no rejection, in the order the table lists them."""
        return tuple(message for message, texts in self.named.items() if not texts)

    def ambiguous(self) -> dict[str, tuple[str, ...]]:
        """Return the rows credited with a piece other rejections of the module build too.

        Each one maps to the pieces that row names which a rejection credited elsewhere also
        builds. Rejections that spell a text the same way count as one for this reading, so the row
        that legitimately covers two branches raising a single message is not reported.
        """
        found: dict[str, tuple[str, ...]] = {}
        for message, texts in self.named.items():
            own = [rejection for row, rejection in self.credited if row == message]
            shared = tuple(dict.fromkeys(text for rejection in self.read if rejection not in own
                                         for text in rejection.texts if text in texts))
            if shared:
                found[message] = shared
        return found

    def documenting(self, built: Built) -> str:
        """Return the row credited with one rejection, so a gap elsewhere is reported by row.

        A rejection no row was credited with is named by its own stem instead; the readings above
        are what hold every rejection to a row, so a reading resting on this one has nothing to say
        about that twice.
        """
        return next((message for message, rejection in self.credited if rejection == built),
                    stem(built))


def coverage(messages: Iterable[str], found: Iterable[Built]) -> Coverage:
    """Credit every text a module builds to the row of one table that names it most specifically.

    A rejection that builds no text of its own is a re-raise of a message built elsewhere, so no
    row can quote it and it is credited to none. A rejection assembled entirely out of joiners has
    no fixed stem a row could quote either, and is reported as named by nobody. The notes a module
    hands a caller to raise are credited the same way, which is how `unexplained` tells the row
    standing for a note from a row quoting a piece of one.

    The attribution is kept alongside the spellings, because a row is read against the rejections
    it was not credited with as well: a quote short enough to be a piece of several of them names
    its own by elimination rather than by the message an operator is holding.
    """
    quoted = list(dict.fromkeys(messages))
    read = list(found)
    named: dict[str, list[str]] = {message: [] for message in quoted}
    unnamed: list[Built] = []
    credited: list[tuple[str, Built]] = []
    for rejection in read:
        if not any(rejection.texts):
            continue
        matched = {message: rejection.matched_texts(message) for message in quoted}
        claimed = [message for message, texts in matched.items() if texts]
        if not claimed:
            unnamed.append(rejection)
            continue
        # Length orders specificity; the name breaks a tie so one reading cannot depend on which
        # row a table happens to list first.
        best = max(claimed, key=lambda message: (len(message), message))
        named[best].extend(matched[best])
        credited.append((best, rejection))
    return Coverage({message: tuple(dict.fromkeys(texts)) for message, texts in named.items()},
                    tuple(unnamed), tuple(read), tuple(credited))


def unexplained(module: str, found: Coverage) -> tuple[str, ...]:
    """Return the rows of one table that neither name a rejection nor quote a note of *module*.

    A table also quotes the notes a module hands back for a caller to raise - an absent log tail
    reaches an operator inside the message of whoever read it - and those rows are credited with no
    rejection by construction. What remains is a row a more specific row already covers: a second
    fix for one failure, where one of the two is stale.

    Which rows those are is read by specificity on the note side too, because a note is built from
    pieces the same way a message is: held by bare containment, the exemption would cover any row
    that happens to sit inside one of them - the joiner of a note, a second piece of a note another
    row already stands for, or a quote cut down from the message of a rejection until it landed
    inside a note - and a row explaining nothing would pass as a row explaining a note. A row is
    therefore exempt only while it is the row that names some note of the module most specifically.
    """
    explained = coverage(tuple(found.named), returned_texts(module).notes).named
    return tuple(message for message in found.shadowed() if not explained[message])


def displayed_rows(tree: ast.Module, node: ast.AST) -> list[list[ast.AST]] | None:
    """Return the cells of each row one parameterization carries, by the row the table declares.

    A table is written out as a display of rows, or comprehended out of a named one - which is how a
    table that names its rows is passed to `parametrize`, since the ids are one column of it and the
    arguments are the rest. A comprehension is resolved by binding its targets to the cells of each
    row and picking the ones its element names, so both spellings read as the same rows. Anything
    else is returned as no rows at all: a table assembled some third way would otherwise be read as
    an empty one, and every sentence it carries would silently go unnamed.
    """
    rows = bound_rows(tree, node)
    if rows is not None:
        return [row_cells(row) for row in rows]
    if not (isinstance(node, (ast.ListComp, ast.GeneratorExp)) and len(node.generators) == 1):
        return None
    loop = node.generators[0]
    table = bound_rows(tree, loop.iter)
    if table is None or loop.ifs:
        return None
    bound = [stated_name(piece) for piece in row_cells(loop.target)]
    picked = [stated_name(piece) for piece in row_cells(node.elt)]
    if any(name not in bound for name in picked):
        return None
    found = []
    for row in table:
        cells = row_cells(row)
        if len(cells) != len(bound):
            return None
        carried = dict(zip(bound, cells))
        found.append([carried[name] for name in picked])
    return found


def bound_rows(tree: ast.Module, node: ast.AST) -> list[ast.AST] | None:
    """Return the rows one display of a table carries, through the name it is bound to if any."""
    if isinstance(node, ast.Name):
        bound = bound_values(tree).get(node.id, ())
        if len(bound) != 1:
            return None
        node = bound[0]
    return list(node.elts) if isinstance(node, (ast.List, ast.Tuple)) else None


def row_cells(node: ast.AST) -> list[ast.AST]:
    """Return the cells of one row, which is a single cell wherever a table has one column."""
    return list(node.elts) if isinstance(node, (ast.Tuple, ast.List)) else [node]


def pattern_pieces(tree: ast.Module, node: ast.AST, seen: frozenset[str] = frozenset()) -> list[str]:
    """Return the literal pieces one pattern spells, with an empty piece wherever it interpolates.

    A sentence is written at the `pytest.raises` driving a case, bound to a name beside it, or
    assembled out of both, and a value it interpolates is whatever the case planted - so the text
    around that value is all the pattern asserts the message carries.
    """
    if isinstance(node, ast.Constant):
        return [node.value] if isinstance(node.value, str) else [""]
    if isinstance(node, ast.JoinedStr):
        return [piece for value in node.values for piece in pattern_pieces(tree, value, seen)]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return (pattern_pieces(tree, node.left, seen)
                + pattern_pieces(tree, node.right, seen))
    if isinstance(node, ast.Name) and node.id not in seen:
        bound = bound_values(tree).get(node.id, ())
        if len(bound) == 1:
            return pattern_pieces(tree, bound[0], seen | {node.id})
    return [""]


def literal_runs(pieces: Iterable[str]) -> tuple[str, ...]:
    """Return the runs of literal text a pattern asserts, cut at each gap and metacharacter.

    An escaped metacharacter is text the message carries, which is how a case matching on a message
    that interpolates an exit code spells the brackets around it, so the escape is read off and the
    character kept. Everything else a pattern spends on shape ends the run it was in.
    """
    runs: list[str] = []
    current: list[str] = []
    for piece in pieces:
        escaped = False
        for char in piece:
            if escaped:
                current.append(char)
                escaped = False
            elif char == "\\":
                escaped = True
            elif char in METACHARACTER:
                runs.append("".join(current))
                current = []
            else:
                current.append(char)
        runs.append("".join(current))
        current = []
    return tuple(run for run in runs if run)


def escaped_text(node: ast.AST) -> ast.AST | None:
    """Return the text one escaped pattern is built from, or nothing for a pattern of any other kind.

    `re.escape` spends nothing on shape: every character of its argument is one the message has to
    carry, which is the most exact way a case can hold a refusal to its sentence. Reading such an
    argument as a pattern would cut it at the first parenthesis the sentence itself contains - the
    brackets around a measurement, the flags a message names - and credit the case with the piece in
    front of that instead of with the whole sentence it actually asserted.
    """
    if not (isinstance(node, ast.Call) and len(node.args) == 1
            and isinstance(node.func, ast.Attribute)):
        return None
    holder, called = ESCAPED_BY
    return node.args[0] if (node.func.attr == called
                            and stated_name(node.func.value) == holder) else None


def matched_sentence(tree: ast.Module, node: ast.AST) -> str:
    """Return the sentence one `match=` pattern holds a refusal to: its longest run of literal text.

    Only the longest run is read, because the rest of a pattern is the shape around it - a joiner,
    an anchor, the brackets of an interpolated value - and a run of that kind is a piece every
    branch of a module builds. A case whose pattern spells no run of its own therefore holds no
    sentence, and is reported as naming nothing rather than as naming whatever it sits inside. A
    pattern built by escaping a text carries no shape, so that text is read as a case asserting it
    outright would be read.
    """
    escaped = escaped_text(node)
    if escaped is not None:
        return asserted_sentence(tree, escaped)
    return longest(literal_runs(pattern_pieces(tree, node)))


def asserted_sentence(tree: ast.Module, node: ast.AST) -> str:
    """Return the sentence one assertion about a caught message holds: its longest literal piece.

    An assertion compares text rather than matching a pattern, so nothing here is read as shape -
    the parentheses around an exit code are text the message carries. Only the gaps at the values
    the case planted cut it, and the longest piece between them is what it asserts of its own.
    """
    return longest(pattern_pieces(tree, node))


def longest(pieces: Iterable[str]) -> str:
    """Return the longest of several spelled pieces, or no piece at all where none was spelled."""
    spelled = [piece for piece in pieces if piece]
    return max(spelled, key=len) if spelled else ""


@dataclass(frozen=True)
class Case(Built):
    """One case of a test module and the sentences it holds a refusal to, under its pytest id.

    A case is named by the function it is written as, or, where a table parameterizes it, by the id
    that table declares for the row carrying its sentence. A sentence held anywhere else - in a row
    of a table that declares no ids, or in a helper several cases call - is carried under no name:
    pytest numbers such a row by position, and a helper is not a case anyone can run, so neither is
    a name a guide could be bound to. Such a sentence is kept rather than dropped, so a refusal
    driven only from there is reported as driven by nothing nameable instead of as undriven.
    """

    name: str | None


def named_cases(module: str) -> tuple[Case, ...]:
    """Return the cases of one test module that hold a refusal to a sentence, by their pytest id.

    A case holds a sentence at the expectation driving the refusal - the `match=` of a
    `pytest.raises`, or the pattern `assertRaisesRegex` takes beside the class it expects - or in an
    assertion about the message of the exception it caught; all of them are read, because a case
    that also asserts what else the failure left behind catches the exception first and compares its
    message afterwards. A refusal caught through a helper of the case's own class reads the same
    way: the helper hands the exception back and the sentence is written in the case, which is the
    side that has a name. Nothing else is read: a fixture key or a planted value that happens to
    read as a piece of the message would otherwise stand in for a sentence no case ever asserted.
    """
    tree = parsed(module)
    helpers = catching_helpers(tree)
    held: dict[str | None, list[str]] = {}

    def add(name: str | None, sentence: str) -> None:
        if sentence:
            held.setdefault(name, []).append(sentence)

    def expected(case: ast.AST | None, owner: str | None, node: ast.AST) -> None:
        """Read the pattern one expectation matches on, through the table parameterizing it.

        A table may supply the sentence itself and leave the case to escape it into a pattern, so
        the column is resolved through that escape as well; the rows of such a table carry text.
        """
        escaped = escaped_text(node)
        column = node if escaped is None else escaped
        parameterized = (parameterized_sentences(tree, case, column.id, escaped=escaped is not None)
                         if isinstance(column, ast.Name) and case is not None else None)
        if parameterized is None:
            add(owner, matched_sentence(tree, node))
            return
        for declared, sentence in parameterized:
            add(f"{owner}[{declared}]" if owner and declared else None, sentence)

    def asserted(owner: str | None, sides: Iterable[ast.AST], caught: Caught) -> None:
        """Read what one assertion about a caught message compares it with, where it reads one."""
        sides = list(sides)
        if not any(caught.read(side) for side in sides):
            return
        for side in sides:
            if not isinstance(side, ast.Call) and not caught.read(side):
                add(owner, asserted_sentence(tree, side))

    def reported(owner: str | None, sides: Iterable[ast.AST]) -> None:
        """Read what one assertion about the output of a command compares that output with.

        A sentence held this way is held by the same case under the same name; what differs is only
        how the refusal reached it. The call reading the stream is never read as a sentence itself,
        as a call is never read as one in an assertion about a caught message either.
        """
        sides = list(sides)
        if not any(reports_output(side) for side in sides):
            return
        for side in sides:
            if not isinstance(side, ast.Call) and not reports_output(side):
                add(owner, asserted_sentence(tree, side))

    def read(node: ast.AST, case: ast.AST | None, caught: Caught) -> None:
        """Read one node for a sentence, under the case whose body it is written in.

        The case is the outermost function around it: a sentence written in a helper nested there
        is still asserted by the case pytest runs, and the table parameterizing it is declared on
        that same function. The case is carried down rather than resolved per node, because
        resolving it means walking the whole suite again for every node of it, and what the case
        bound to a refusal it caught is carried with it for the same reason.
        """
        if case is None and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            case, caught = node, caught_in(node, helpers)
        owner = case.name if case is not None and case.name.startswith(A_CASE) else None
        if isinstance(node, ast.Call):
            called = getattr(node.func, "attr", None)
            if called == "raises":
                for keyword in node.keywords:
                    if keyword.arg == MATCHED_AT:
                        expected(case, owner, keyword.value)
            if called == MATCHED_POSITIONALLY and len(node.args) > 1:
                expected(case, owner, node.args[1])
            if called in ASSERTED_BY:
                asserted(owner, node.args, caught)
                reported(owner, node.args)
        if isinstance(node, ast.Compare) and all(isinstance(operator, HOLDS_A_SENTENCE)
                                                 for operator in node.ops):
            asserted(owner, (node.left, *node.comparators), caught)
            reported(owner, (node.left, *node.comparators))
        for child in ast.iter_child_nodes(node):
            read(child, case, caught)

    read(tree, None, Caught(frozenset(), frozenset(), helpers))
    return tuple(Case(texts=tuple(dict.fromkeys(sentences)), name=name)
                 for name, sentences in held.items())


@dataclass(frozen=True)
class Caught:
    """What one case of a suite reads the message of a refusal it caught off.

    Three spellings reach the same message, and the first two are scoped to the case that wrote
    them: the exception a catching block bound there, a name the case bound to that message or to a
    helper handing one back, and a call to such a helper, which is the same wherever it is written.
    Scoping the first two is what keeps the reading to a caught refusal - `.value` is an attribute
    of all sorts of things, and a name planted under the same spelling elsewhere in the suite is
    some other value entirely.
    """

    holders: frozenset[str]
    handed: frozenset[str]
    helpers: frozenset[str]

    def read(self, node: ast.AST) -> bool:
        """Say whether one expression reads the message of a refusal this case caught."""
        node = node.value if isinstance(node, ast.Await) else node
        if isinstance(node, ast.Name):
            return node.id in self.handed
        if isinstance(node, ast.Attribute):
            return (node.attr in CAUGHT and isinstance(node.value, ast.Name)
                    and node.value.id in self.holders)
        if isinstance(node, ast.Call):
            if stated_name(node.func) == "str":
                return any(self.read(argument) for argument in node.args)
            return getattr(node.func, "attr", None) in self.helpers
        return False


def reports_output(node: ast.AST) -> bool:
    """Say whether one expression reads the output of a command the case ran.

    The stream is read off whatever the harness of the suite hands back - an attribute of the
    completed process, or that process out of the mapping a helper returns - and through a call of
    the suite that reshapes it, because a refusal printed as a framed panel is flattened to one line
    before it is compared. Only the arguments of such a call are followed: what it is named says
    nothing, while a call reading the stream in its arguments hands back what it read of it.

    Nothing is scoped to the case here, unlike a caught message: `stderr` and `stdout` are the
    streams of a command and name nothing else a case of this checkout compares a sentence against,
    whereas `.value` is an attribute of all sorts of things.
    """
    node = node.value if isinstance(node, ast.Await) else node
    if isinstance(node, ast.Attribute):
        return node.attr in REPORTED or reports_output(node.value)
    if isinstance(node, ast.Subscript):
        return reports_output(node.value)
    if isinstance(node, ast.Call):
        return any(reports_output(argument) for argument in node.args)
    return False


def caught_in(case: ast.AST, helpers: frozenset[str]) -> Caught:
    """Return what one case reads a caught message off, read over its whole body.

    A catching block is written in the case or in a function nested in it, and either way the case
    is the one pytest runs, so both are read; the names it binds to the message are resolved
    afterwards, because a helper handing one back is named without any block of the case at all.
    """
    holders = frozenset(item.optional_vars.id for node in ast.walk(case)
                        if isinstance(node, (ast.With, ast.AsyncWith))
                        for item in node.items
                        if isinstance(item.context_expr, ast.Call)
                        and getattr(item.context_expr.func, "attr", None) in CATCHES
                        and isinstance(item.optional_vars, ast.Name))
    found = Caught(holders, frozenset(), helpers)
    return Caught(holders, frozenset(target.id for node in ast.walk(case)
                                     if isinstance(node, ast.Assign) and found.read(node.value)
                                     for target in node.targets
                                     if isinstance(target, ast.Name)), helpers)


def hands_back_a_refusal(node: ast.AST, helpers: frozenset[str]) -> bool:
    """Say whether one function returns a refusal it caught, or the message of one."""
    caught = caught_in(node, helpers)
    return any(isinstance(statement, ast.Return) and statement.value is not None
               and caught.read(statement.value) for statement in ast.walk(node))


def catching_helpers(module: ast.Module) -> frozenset[str]:
    """Return the helpers of one suite that catch a refusal and hand it, or its message, back.

    A test class may drive a family of refusals through one helper of its own and assert each
    message in the case that called it, which is where the name is. The helper is identified by what
    it hands back - the exception a catching block bound, or the text of it - so a helper returning
    anything else cannot let a planted value stand in for a sentence no case asserted. One handing
    back what another helper caught is read as one too, which is why the reading is repeated until
    it stops growing: a suite is free to catch the refusal in one place and shape it in another. A
    case is never read as one: a case asserts its own sentence, and nothing calls it.
    """
    helpers: frozenset[str] = frozenset()
    while True:
        found = frozenset(node.name for node in ast.walk(module)
                          if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                          and not node.name.startswith(A_CASE)
                          and hands_back_a_refusal(node, helpers))
        if found <= helpers:
            return helpers
        helpers |= found


def parameterized_cells(tree: ast.Module, case: ast.AST,
                        argument: str) -> list[tuple[str | None, ast.AST]] | None:
    """Return the cell each row of one parameterized case carries in one column, with its id.

    `None` is returned for an argument no table of this case parameterizes, which is how a value
    bound to a module constant beside the case is told from one a table supplies. A row of a table
    that declares no ids carries its cell under no declared id.
    """
    found: list[tuple[str | None, ast.AST]] = []
    parameterized = False
    for decorator in getattr(case, "decorator_list", []):
        if not (isinstance(decorator, ast.Call)
                and getattr(decorator.func, "attr", None) == "parametrize"):
            continue
        names = [piece.strip() for piece in ",".join(string_literals(decorator.args[0])).split(",")]
        if argument not in names:
            continue
        parameterized = True
        column = names.index(argument)
        rows = displayed_rows(tree, decorator.args[1]) or []
        ids = [keyword.value for keyword in decorator.keywords if keyword.arg == DECLARED_IDS]
        declared = [declared_id(row) for row in (displayed_rows(tree, ids[0]) or ())] if ids else []
        for index, row in enumerate(rows):
            if column >= len(row):
                continue
            found.append((declared[index] if index < len(declared) else None, row[column]))
    return found if parameterized else None


def parameterized_sentences(tree: ast.Module, case: ast.AST, argument: str, *,
                            escaped: bool = False) -> list[tuple[str | None, str]] | None:
    """Return the sentence each row of one parameterized case carries, with the id it declares.

    A row whose sentence the case escapes into its pattern carries text rather than a pattern, and
    is read as such.
    """
    cells = parameterized_cells(tree, case, argument)
    if cells is None:
        return None
    read = asserted_sentence if escaped else matched_sentence
    return [(declared, read(tree, cell)) for declared, cell in cells]


def declared_id(row: Iterable[ast.AST]) -> str | None:
    """Return the id one row of an `ids=` table declares, which is a single text spelled outright.

    A row spelling anything else - a computed name, several literals - declares an id this reading
    cannot predict, and the sentence it carries is reported under no name rather than under a guess.
    """
    spelled = [text for cell in row for text in string_literals(cell)]
    return spelled[0] if len(spelled) == 1 else None


@dataclass(frozen=True)
class Driven:
    """Which case of a test suite drives each refusal a guide sends an operator to, by pytest id.

    A row of a table states the fix for a failure, and the reading above holds the quote in it to
    the statement that builds the message; what neither holds is that the failure is still reached.
    A case named after it is what closes that, and the name is the point: a refusal whose case is
    numbered by the position of a table row cannot be cited by a row, a reviewer, or the next
    person to touch the module, so a sentence carried under no name counts as none.
    """

    read: tuple[Built, ...]
    # One record per (case id, sentence, refusal) the reading credited, so a sentence can be read
    # back against the refusals it names besides the one it was credited with.
    credited: tuple[tuple[str | None, str, Built], ...]

    def drivers(self, built: Built) -> tuple[str, ...]:
        """Return the named cases that drive one refusal."""
        return tuple(dict.fromkeys(name for name, _, found in self.credited
                                   if found == built and name))

    def undriven(self) -> tuple[Built, ...]:
        """Return the refusals no case of the suite drives at all."""
        return tuple(built for built in self.read
                     if not any(found == built for _, _, found in self.credited))

    def positional(self) -> tuple[Built, ...]:
        """Return the refusals driven only from a row pytest numbers rather than names."""
        return tuple(built for built in self.read
                     if any(found == built for _, _, found in self.credited)
                     and not self.drivers(built))

    def unspecific(self) -> dict[str, tuple[str, ...]]:
        """Return the sentences that name more than one refusal, by the case holding each.

        A case holding a sentence this short was credited with its refusal by containment alone: the
        stem it shares is one several branches of the module build, so the case goes on passing
        while the refusal it was written for is reworded into one of the others.
        """
        found: dict[str, tuple[str, ...]] = {}
        for name, sentence, _ in self.credited:
            stems = tuple(dict.fromkeys(stem(built) for built in self.read
                                        if names_refusal(sentence, built)))
            if len(stems) > 1:
                found[f"{name or 'an unnamed row'}: {sentence}"] = stems
        return found


def stem(built: Built) -> str:
    """Return the longest text one statement spells, which is the stem of the message it builds."""
    return max(built.texts, key=len) if built.texts else ""


def names_refusal(sentence: str, built: Built) -> bool:
    """Say whether one sentence a case holds names the refusal one statement builds.

    They meet at the stem, and either may be the longer of the two: a case matching on a fragment
    holds less than the stem, while a case comparing the whole rendered message holds more - the
    values the refusal interpolates are in it as the case planted them. Either side spelling no name
    at all names nothing: a case holding the separator in front of a measurement would otherwise be
    credited with every refusal that punctuates a measurement the same way.
    """
    spelled = stem(built)
    return bool(spelled and A_NAME.search(spelled) and A_NAME.search(sentence)
                and (sentence in spelled or spelled in sentence))


def driven(found: Iterable[Built], cases: Iterable[Case]) -> Driven:
    """Credit each refusal to the cases that hold a sentence naming it.

    A statement that spells no text of its own is a re-raise of a message built elsewhere, so no
    case can name it here and it is left out of the reading, as it is left out of coverage. One
    spelling nothing but punctuation is read the same way: a statement re-raising a caught failure
    under the task it came from builds the separator and nothing else, so there is no sentence for
    any case to name, and what it prefixes is held by whichever case names the refusal it wraps.
    """
    read = tuple(built for built in found if A_NAME.search(stem(built)))
    cases = tuple(cases)
    return Driven(read, tuple((case.name, sentence, built) for built in read for case in cases
                              for sentence in case.texts if names_refusal(sentence, built)))


def held_refusals(suite: str) -> dict[str, tuple[str, ...]]:
    """Return the modules one test suite holds the refusals of, with the suites credited for each.

    A suite says what it holds by the call it makes: the crediting reading, over the rejections of a
    module it names, given the cases of one or more suites. The module is spelled outright, bound to
    a constant of the suite, or carried by the table parameterizing the case - a suite holding
    several modules writes the third - and all three are resolved, because the point of reading them
    together is that no module of the checkout drops out of it silently.

    The suites are read because they are what the sentences come from: a tool whose entry point
    refuses before it reads anything is driven from the command-line suite beside its own, and every
    sentence held there is one this reading has to weigh against the other modules as well.

    Which argument of that call carries which is bound by the names the crediting reading declares,
    not by the order this checkout's suites write them in, so a suite reworded into keywords keeps
    the module it holds in the ledger instead of dropping out of it unread.

    A module built by a call is not read: a case of the readings' own suite writes a synthetic module
    into a tree of its own and holds the reading to that, which is no module of this checkout and
    nothing another module could collide with. A name that resolves to no spelling, a call whose
    cases come from somewhere this reading cannot follow, and a call handing the rejections of a
    module through arguments this reading cannot bind at all, are refused instead - each is a module
    of the checkout this reading would otherwise stop at.
    """
    tree = parsed(suite)
    found: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and stated_name(node.func) == HELD_BY):
            continue
        handed = crediting_arguments(node)
        if handed is None:
            if not any(isinstance(inner, ast.Call) and stated_name(inner.func) == HELD_OVER
                       for inner in ast.walk(node)):
                continue
            raise ValueError(f"{suite}: a refusal reading is held over the rejections of a module "
                             "through arguments this reading cannot bind")
        over, cases = handed
        if not (isinstance(over, ast.Call) and stated_name(over.func) == HELD_OVER and over.args):
            continue
        named = over.args[0]
        if not isinstance(named, (ast.Constant, ast.Name)):
            continue
        held = module_spellings(tree, node, named, suite)
        credited = [spelling for read in ast.walk(cases)
                    if isinstance(read, ast.Call) and stated_name(read.func) == CREDITED_TO
                    and read.args and isinstance(read.args[0], (ast.Constant, ast.Name))
                    for spelling in module_spellings(tree, node, read.args[0], suite)]
        if not credited:
            raise ValueError(f"{suite}: the refusal reading held over {', '.join(held)} is credited "
                             "to cases this reading cannot follow")
        for module in held:
            found.setdefault(module, []).extend(credited)
    return {module: tuple(dict.fromkeys(suites)) for module, suites in found.items()}


def crediting_arguments(call: ast.Call) -> tuple[ast.AST, ast.AST] | None:
    """Return the refusals and the cases one crediting call hands the reading, or nothing.

    The two are bound by the names the crediting reading declares rather than by position, because
    position is only how this checkout's suites happen to write the call today: a suite reworded
    into `driven(cases=..., found=...)` states the same thing, and reading position alone would drop
    the module it holds out of the ledger with nothing saying so. The names are read off that
    reading's own signature, so renaming a parameter cannot leave this one answering to a name the
    call can no longer spell.

    Nothing is returned for a call this binding cannot follow - an argument unpacked from a sequence
    or a mapping, one spelled both ways, one the reading does not declare, or a call handed too few
    arguments to read. Whether that is a module leaving the ledger or a reading of something else
    entirely is the caller's to judge: the readings of the two guides credit the rows of a table
    rather than the rejections of a module, and are handed what a table attributes in the first
    position, so a call this binding does follow is read on by what stands there.
    """
    declared = tuple(inspect.signature(driven).parameters)
    if (len(call.args) > len(declared)
            or any(isinstance(handed, ast.Starred) for handed in call.args)):
        return None
    bound: dict[str, ast.AST] = dict(zip(declared, call.args))
    for keyword in call.keywords:
        if keyword.arg is None or keyword.arg not in declared or keyword.arg in bound:
            return None
        bound[keyword.arg] = keyword.value
    over, cases = declared[:2]
    return (bound[over], bound[cases]) if over in bound and cases in bound else None


def held_across(suites: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """Return the modules a group of test suites hold the refusals of, with every suite credited.

    A module is held by more than one suite where a suite of its own reads it beside the suite of
    the command entering it, so the suites are collected per module rather than per call: what the
    reading below weighs is every case the module may be credited from, wherever it is written.
    """
    held: dict[str, tuple[str, ...]] = {}
    for suite in suites:
        for module, credited in held_refusals(suite).items():
            held[module] = tuple(dict.fromkeys(held.get(module, ()) + credited))
    return held


def shared_drivers(held: Mapping[str, Iterable[str]]) -> dict[str, tuple[str, ...]]:
    """Return each sentence a suite holds that names the refusals of several modules it is read for.

    `driven()` credits the refusals of a single module, and `names_refusal()` credits a sentence by
    containment, so a sentence written for the module being read names a refusal of another module
    just as readily. Two shapes do that. Two tools may refuse the same thing in the same words, and
    then no sentence any case holds can say which of them spoke. Or a message may interpolate a value
    at both ends, leaving a joiner for a stem, which a longer sentence of some other tool carries as
    a piece of its own.

    Neither is a wrong credit on its own. A reading is handed the cases of named suites, so a module
    can only be credited with a case of a suite it is read from, and a sentence held somewhere those
    readings never meet names the second refusal without ever standing in for it. What is read here
    is therefore the sentences of each suite against the modules credited from that suite alone: a
    sentence naming the refusals of two of them is one neither reading can tell from a case that
    drove the other tool, and the tool nothing drove reads as covered. A suite feeding one module is
    read for nothing, and so is a module no such suite reaches; of the rest, the refusals read are
    the ones carrying a name, as `driven()` reads them, since a statement spelling none is credited
    to no case in the first place.
    """
    credited: dict[str, list[str]] = {}
    for module, suites in held.items():
        for suite in suites:
            credited.setdefault(suite, []).append(module)
    read = {module: tuple(built for built in rejections(module) if A_NAME.search(stem(built)))
            for modules in credited.values() if len(modules) > 1 for module in modules}
    found: dict[str, tuple[str, ...]] = {}
    for suite, modules in credited.items():
        for case in named_cases(suite) if len(modules) > 1 else ():
            for sentence in case.texts:
                naming = tuple(sorted(module for module in modules
                                      if any(names_refusal(sentence, one) for one in read[module])))
                if len(naming) > 1:
                    found[f"{suite}:{case.name or 'an unnamed row'}: {sentence}"] = naming
    return found


def module_spellings(tree: ast.Module, call: ast.AST, named: ast.AST, suite: str) -> list[str]:
    """Return the modules one argument of a held reading names, through whatever spells it.

    A table parameterizing the case is read first, since a parameter is what the rows of such a
    table are bound to, and a constant of the suite is read where no table supplies one. Both
    arguments of such a reading name a module of this checkout - the tool whose refusals are read,
    and the suite each sentence comes from - so the refusal below says which name it could not
    resolve rather than which of the two positions carried it.
    """
    if isinstance(named, ast.Constant):
        return spelled_modules(tree, named)
    case = next((scope for scope in enclosing_scopes(tree, call)
                 if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
    carried = parameterized_cells(tree, case, named.id) if case is not None else None
    cells = [cell for _, cell in carried] if carried is not None else [named]
    found = [text for cell in cells for text in spelled_modules(tree, cell)]
    if not found:
        raise ValueError(f"{suite}: the refusal reading names {named.id}, which spells no module "
                         "this reading can resolve")
    return found


def spelled_modules(tree: ast.Module, cell: ast.AST) -> list[str]:
    """Return the module one cell of such a table spells, outright or through a constant."""
    spelled = string_literals(cell)
    if spelled or not isinstance(cell, ast.Name):
        return spelled
    bound = bound_values(tree).get(cell.id, ())
    return string_literals(bound[0]) if len(bound) == 1 else []


@dataclass(frozen=True)
class Verdict(Built):
    """One verdict a tool files into the report a reviewer acts on, and the statuses it files it at.

    A tool that audits a record does not reject it: it files a verdict per check and leaves the
    reviewer to read them, so the counterpart of a rejection here is one call that files one - the
    name it files the verdict under, which is the column a reviewer greps and a guide tabulates,
    and the pieces of the sentence it renders beside it, read the way a rejection's message is read.
    The statuses say which of them a branch can file: a check the tool only ever reports is not a
    failure anyone can be sent to, and a name filed at a failure by several branches needs each one
    told apart, because the name alone cannot say which branch a reviewer is looking at.
    """

    name: str | None
    statuses: frozenset[str]

    def fails(self) -> bool:
        """Say whether this statement can file its verdict as a failure."""
        return FAILED_STATUS in self.statuses


def spelled_texts(node: ast.AST) -> list[str]:
    """Return the pieces of text one expression spells, leaving out the values it interpolates.

    A detail is assembled the way a message is - a literal, an f-string, a branch appended to one -
    and what it spells is the text between the gaps. The literals inside a gap are not part of it:
    the key an interpolation looks a recorded quantity up under is text no reviewer ever reads, and
    it is often the longest literal of the statement, which would make it the stem of the sentence.
    """
    if isinstance(node, ast.Constant):
        return [node.value] if isinstance(node.value, str) else []
    if isinstance(node, ast.JoinedStr):
        return [part.value for part in node.values
                if isinstance(part, ast.Constant) and isinstance(part.value, str)]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return spelled_texts(node.left) + spelled_texts(node.right)
    if isinstance(node, ast.IfExp):
        return spelled_texts(node.body) + spelled_texts(node.orelse)
    return []


def filed_texts(tree: ast.Module, node: ast.AST) -> list[str]:
    """Return the pieces of the sentence one filed verdict renders, through a name it was bound to.

    A branch that files the same sentence under two names builds it once and hands both calls the
    local it bound it to, so the pieces of that binding are the sentence of each - resolved like
    any other value a scope decides, rather than left to read as a statement spelling no text.
    """
    if isinstance(node, ast.Name):
        return [text for scope in enclosing_scopes(tree, node)
                for value in bound_values(scope).get(node.id, ())
                for text in spelled_texts(value)]
    return spelled_texts(node)


def filed_names(tree: ast.Module, node: ast.AST) -> tuple[str, ...]:
    """Return the names one call files its verdict under, which a branch may spell three ways.

    A name is spelled outright, bound to a local the whole helper files under - which is how a
    helper that files one check names it once - or composed out of the quantity being reconciled
    and a suffix, which files one verdict per value the loop carries and so names as many. A name
    spelled any other way is returned as none, which reports the verdict as driven by nothing
    rather than crediting it to whatever a looser reading would have guessed.
    """
    if isinstance(node, ast.Constant):
        return (node.value,) if isinstance(node.value, str) else ()
    scopes = enclosing_scopes(tree, node)
    if isinstance(node, ast.Name):
        return tuple(dict.fromkeys(
            text for scope in scopes for value in bound_values(scope).get(node.id, ())
            for text in string_literals(value)))
    if isinstance(node, ast.JoinedStr):
        appended = "".join(value.value for value in node.values
                           if isinstance(value, ast.Constant) and isinstance(value.value, str))
        carried = {name.id for value in node.values if isinstance(value, ast.FormattedValue)
                   for name in ast.walk(value.value) if isinstance(name, ast.Name)}
        return tuple(dict.fromkeys(
            f"{head}{appended}" for scope in scopes for loop in ast.walk(scope)
            if isinstance(loop, ast.For)
            and carried & {name.id for name in ast.walk(loop.target) if isinstance(name, ast.Name)}
            for head in string_literals(loop.iter)))
    return ()


def verdicts(module: str, *, filed_by: str = FILED_BY) -> tuple[Verdict, ...]:
    """Return one record per verdict one module files, in the order the parser reads them."""
    tree = parsed(module)
    found: list[Verdict] = []
    for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
        if stated_name(call.func) != filed_by or len(call.args) < 3:
            continue
        filed_at = frozenset(name.id for name in ast.walk(call.args[1])
                             if isinstance(name, ast.Name)) & frozenset(STATUS_NAMES)
        texts = tuple(dict.fromkeys(filed_texts(tree, call.args[2])))
        for name in filed_names(tree, call.args[0]) or (None,):
            found.append(Verdict(texts=texts, name=name, statuses=filed_at))
    return tuple(found)


@dataclass(frozen=True)
class Readings:
    """The helpers one suite reads a filed report through, and the status it reads as a failure.

    They are named rather than discovered: a suite reads a report through helpers of its own, and
    a reading that took any call handing back a list of names would credit a case with a verdict it
    only asserted was reported, or was absent, instead of with one it asserted had failed.
    """

    listed: str = "failures"
    status: str = "statuses"
    detail: str = "details"
    failed: str = FAILED_STATUS


@dataclass(frozen=True)
class Filing:
    """What one case of a suite reads back off a filed report, under the name pytest runs it under.

    A case drives a failure by the name it is filed under - the column the report prints - and holds
    the branch that filed it by the sentence it holds that name's detail to. Both are read, because
    the name says a reviewer will see the row at all and the sentence says which branch wrote it.
    A sentence is kept as the pieces it spells rather than as its longest one, since a case holding
    a whole rendered detail spells every piece of the branch and the one it spends most of its
    length on is the tail, which is not where two branches of a name differ.
    """

    name: str | None
    failed: frozenset[str]
    held: tuple[tuple[str, tuple[str, ...]], ...]


def reads_report(node: ast.AST, helper: str) -> bool:
    """Say whether one expression reads a report through one helper, however it is wrapped.

    A case comparing a whole list of failures sorts it first, since the order they were filed in is
    not what it asserts, so the wrapper is read off before the call under it is recognized.
    """
    while isinstance(node, ast.Call) and stated_name(node.func) in SORTED_BY and node.args:
        node = node.args[0]
    return isinstance(node, ast.Call) and stated_name(node.func) == helper


def read_under(node: ast.AST, helper: str) -> str | None:
    """Return the verdict name one expression reads out of a report, where it reads one by name."""
    if (isinstance(node, ast.Subscript) and reads_report(node.value, helper)
            and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)):
        return node.slice.value
    return None


def spelled_pieces(tree: ast.Module, node: ast.AST) -> tuple[str, ...]:
    """Return the pieces of text one assertion spells, through a name the case bound it to.

    A case holding two rows of one report to the same sentence binds it beside them, so the pieces
    of that binding are what each of those assertions spells. It is resolved against the scopes the
    assertion sits in, as the tool's own statements are, and only where the scope binding it binds
    it once: a name a branch decides spells no one sentence any assertion could be held to.
    """
    if isinstance(node, ast.Name):
        for scope in enclosing_scopes(tree, node):
            bound = bound_values(scope).get(node.id, ())
            if bound:
                node = bound[0] if len(bound) == 1 else node
                break
    return tuple(piece for piece in pattern_pieces(tree, node) if piece)


def filings(module: str, readings: Readings = Readings()) -> tuple[Filing, ...]:
    """Return what each case of one test suite asserts about the failures a report filed.

    Four shapes are read, and all of them are assertions about a report a case drove a tool to
    file: a name listed among the failures, a name whose status is the failing one, the whole list
    of names a result failed, and the detail filed under one name. Nothing else is read - a status
    asserted to be anything else, and a name asserted to be absent, are the opposite claim - and a
    sentence is read the way an assertion about a caught message is read, so what a case planted
    in it cuts the pieces it is credited with rather than passing for text the tool built.
    """
    tree = parsed(module)
    failed: dict[str | None, set[str]] = {}
    held: dict[str | None, list[tuple[str, tuple[str, ...]]]] = {}

    def assertion(owner: str | None, node: ast.Compare) -> None:
        sides = [node.left, *node.comparators]
        for operator, left, right in zip(node.ops, sides, sides[1:]):
            if isinstance(operator, ast.In) and isinstance(left, ast.Constant):
                if reads_report(right, readings.listed):
                    failed.setdefault(owner, set()).add(left.value)
                name = read_under(right, readings.detail)
                if name is not None:
                    held.setdefault(owner, []).append((name, spelled_pieces(tree, left)))
            if not isinstance(operator, ast.Eq):
                continue
            for side, other in ((left, right), (right, left)):
                if reads_report(side, readings.listed):
                    failed.setdefault(owner, set()).update(
                        cell.value for cell in row_cells(other)
                        if isinstance(cell, ast.Constant) and isinstance(cell.value, str))
                name = read_under(side, readings.status)
                if name is not None and stated_name(other) == readings.failed:
                    failed.setdefault(owner, set()).add(name)
                name = read_under(side, readings.detail)
                if name is not None:
                    held.setdefault(owner, []).append((name, spelled_pieces(tree, other)))

    def read(node: ast.AST, case: ast.AST | None) -> None:
        if case is None and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            case = node
        owner = case.name if case is not None and case.name.startswith(A_CASE) else None
        if isinstance(node, ast.Compare):
            assertion(owner, node)
        for child in ast.iter_child_nodes(node):
            read(child, case)

    read(tree, None)
    return tuple(Filing(name=name, failed=frozenset(failed.get(name, ())),
                        held=tuple(dict.fromkeys(held.get(name, ()))))
                 for name in {**failed, **held})


def tells_apart(pieces: Iterable[str], verdict: Verdict, siblings: Iterable[Verdict]) -> bool:
    """Say whether one sentence names one branch of a verdict and none of its siblings.

    Each piece is held against the stem of each branch, as a guide's quote is, and the sentence
    tells this branch apart when one of them names it and none of them names another branch filed
    under the same name. The exclusion is what keeps the reading honest while every piece is read:
    a piece several branches of a name render - the joiner in front of a recomputed quantity -
    names the name rather than the branch, which is what such an assertion actually states.
    """
    siblings = tuple(siblings)
    pieces = tuple(pieces)
    return (any(names_refusal(piece, verdict) for piece in pieces)
            and not any(names_refusal(piece, other) for piece in pieces for other in siblings))


@dataclass(frozen=True)
class Filed:
    """Which case of a suite drives each failure a report-writing tool files, by pytest id.

    A tool that files its verdicts instead of raising them is read the same three ways a rejection
    is: a failure no case drives is one a guide and a reviewer are promised and nothing reaches, a
    failure driven only from a helper or an unnamed row is one nobody can cite, and a name several
    branches file is one a case driving the name alone cannot tell apart. A verdict whose name the
    reading could not follow is reported as undriven rather than exempted, because a name spelled
    in a way no reading follows is one no case and no row of a guide can be held to either.
    """

    read: tuple[Verdict, ...]
    filings: tuple[Filing, ...]

    def drivers(self, verdict: Verdict) -> tuple[str, ...]:
        """Return the named cases that drive one filed failure."""
        return tuple(dict.fromkeys(filing.name for filing in self.filings
                                   if filing.name and verdict.name in filing.failed))

    def undriven(self) -> tuple[Verdict, ...]:
        """Return the failures no case of the suite drives at all."""
        return tuple(verdict for verdict in self.read
                     if not any(verdict.name in filing.failed for filing in self.filings))

    def positional(self) -> tuple[Verdict, ...]:
        """Return the failures driven only from a helper or a row pytest numbers by position."""
        return tuple(verdict for verdict in self.read
                     if any(verdict.name in filing.failed for filing in self.filings)
                     and not self.drivers(verdict))

    def undistinguished(self) -> tuple[Verdict, ...]:
        """Return the branches of a name several of them file that no case tells from the others.

        A branch that spells no text of its own files a detail some helper built, which no reading
        of this module can name, so it is left out as such a statement is left out of coverage: the
        name is still required to be driven, and the sentence is held wherever that helper is read.
        """
        found: list[Verdict] = []
        for verdict in self.read:
            if not A_NAME.search(stem(verdict)):
                continue
            siblings = tuple(other for other in self.read
                             if other is not verdict and other.name == verdict.name)
            if siblings and not any(
                    tells_apart(pieces, verdict, siblings) for filing in self.filings
                    if filing.name for name, pieces in filing.held if name == verdict.name):
                found.append(verdict)
        return tuple(found)


def filed(found: Iterable[Verdict], asserted: Iterable[Filing]) -> Filed:
    """Credit each failure a tool files to the cases that read it back off the report."""
    return Filed(tuple(verdict for verdict in found if verdict.fails()), tuple(asserted))


@dataclass(frozen=True)
class Group:
    """One group of checks a tool registers: the name it is run under, and the check it selects.

    A tool too large for one pass over a checkout reports in groups, and it hands its findings back
    as sentences appended to a list rather than raising them or filing them at a status. There is
    no statement for a case to name there and no row to read back off a report, and the sentences
    themselves are assembled from pieces - a path, a line number, a fragment of the defect - that no
    case could be held to one by one. What an operator runs, a guide tabulates, and a reviewer is
    handed a count of is the group, so the group is the unit the suite is held to here.
    """

    name: str
    check: str


def groups(module: str, holder: str) -> tuple[Group, ...]:
    """Return the check groups one module-level table of *module* registers, as it writes them.

    Both halves of an entry are read: the key, because that is what an operator selects a group by
    and what a guide's table of groups is held to, and the function, because that is where the
    problems the group reports are found. A key built rather than written is refused for the reason
    a value built rather than named is - an operator cannot run what the source does not spell out -
    and a function the module does not define is refused because this reading could not then follow
    the group to the problems it reports, nor say which of them a case drove.
    """
    table = dispatch_table(module, holder)
    defined = functions(module)
    found: list[Group] = []
    for key, value in zip(table.keys, table.values):
        assert isinstance(key, ast.Constant) and isinstance(key.value, str), (
            f"{module}: an entry of {holder} is keyed by something other than a written name")
        check = stated_name(value)
        assert check in defined, (
            f"{module}: {holder}[{key.value!r}] selects {check}, which this module does not define")
        found.append(Group(name=key.value, check=check))
    return tuple(found)


def unregistered(module: str, holder: str) -> tuple[str, ...]:
    """Return the checks of one module that its own table of groups neither selects nor reaches.

    This is the other direction of the same table, and the gap it reports is the one that passes
    every other reading: a check written with cases of its own but left out of the table runs
    nowhere - not in a contributor's checklist, not in a workflow - while the suite driving it goes
    on passing and the callable goes on being referenced. A check a registered one calls is not
    unregistered: a group splits its work across helpers, and each of those runs whenever it does.
    """
    reaching_checks = reached(module, [group.check for group in groups(module, holder)])
    return tuple(name for name in functions(module)
                 if name.startswith(A_CHECK) and name not in reaching_checks)


@dataclass(frozen=True)
class Report:
    """What one case of a suite states about the reports it drove a tool's checks to write.

    Only a statement that a report carries something is kept, under the name pytest runs the case
    under. The acceptance half of such a suite - every group reporting nothing against the
    repository itself - is the larger half of it and states the opposite, so a reading that took any
    call to a check would credit every group with the case proving the checkout is clean.
    """

    name: str | None
    carried: frozenset[str]


def reaching(module: str, checks: Iterable[str]) -> dict[str, frozenset[str]]:
    """Return, per callable of one suite, the checks a call made inside it reaches.

    A suite drives a group through helpers of its own - one that plants a defect in a checkout and
    hands back what the group reported on it - so a case calling such a helper is driving that
    group, and a reading that stopped at the call would report the group as undriven. A suite
    written as a class is followed the same way, through the methods a case of it reaches on
    `self`, which is the shape `reached` reads a verifier a harness runs in.
    """
    checks = frozenset(checks)
    defined = definitions(module)
    called = {name: {resolved for resolved in (
                         called_name(child.func, definition.owner)
                         for child in ast.walk(definition.node) if isinstance(child, ast.Call))
                     if resolved is not None}
              for name, definition in defined.items()}
    found = {name: set(names) & checks for name, names in called.items()}
    pending = True
    while pending:
        pending = False
        for name, names in called.items():
            for other in names:
                if other in found and not found[other] <= found[name]:
                    found[name] |= found[other]
                    pending = True
    return {name: frozenset(reaches) for name, reaches in found.items()}


def reports(module: str, checks: Iterable[str]) -> tuple[Report, ...]:
    """Return what each case of one suite asserts the report of each check carries.

    Five shapes are read, and every one of them states that a report came back with something in
    it: a report compared against a non-empty list, a length the comparison requires to be at least
    one, a sentence asserted to be among the problems, a problem read back by index, and `any` over
    the report. Nothing else is read, because nothing else states a problem was found - a report
    compared against the empty list or against a length of zero is the acceptance half of the suite,
    a sentence asserted to be absent is the opposite claim, `all` holds vacuously over a report that
    came back empty, and a report compared against a value a table decides both ways states a
    finding for some of its rows and none for the others. It is read at the `assert` and nowhere
    else: a report an assertion prints beside its claim states nothing about what the group found.
    A case written as a method of a class reaches its helpers on `self`, and such a call is
    resolved against the methods its own class declares, the way `reached` resolves one.
    """
    checks = frozenset(checks)
    reaches = reaching(module, checks)
    carried: dict[str | None, set[str]] = {}

    def report_of(node: ast.AST, owner: str | None,
                  bound: dict[str, frozenset[str]]) -> frozenset[str]:
        """Return the checks whose report one expression hands back."""
        while isinstance(node, ast.Call) and stated_name(node.func) in SORTED_BY and node.args:
            node = node.args[0]
        if isinstance(node, ast.Call):
            name = called_name(node.func, owner)
            return frozenset({name} & checks) or reaches.get(name, frozenset())
        if isinstance(node, ast.Name):
            return bound.get(node.id, frozenset())
        return frozenset()

    def counted(node: ast.AST) -> ast.AST | None:
        """Return what one expression takes the length of, where it takes one."""
        if isinstance(node, ast.Call) and stated_name(node.func) == "len" and node.args:
            return node.args[0]
        return None

    def asks_for_one(operator: ast.AST, figure: int, counted_left: bool) -> bool:
        """Say whether one comparison of a length against one figure requires a problem."""
        if isinstance(operator, ast.Eq):
            return figure >= 1
        if counted_left:
            return ((isinstance(operator, ast.Gt) and figure >= 0)
                    or (isinstance(operator, ast.GtE) and figure >= 1))
        return ((isinstance(operator, ast.Lt) and figure <= 0)
                or (isinstance(operator, ast.LtE) and figure <= 1))

    def compared(node: ast.Compare, owner: str | None,
                 bound: dict[str, frozenset[str]]) -> set[str]:
        """Return the checks one comparison states reported a problem."""
        found: set[str] = set()
        sides = [node.left, *node.comparators]
        for operator, left, right in zip(node.ops, sides, sides[1:]):
            if isinstance(operator, ast.In):
                found |= report_of(right, owner, bound)
            for side, other, first in ((left, right, True), (right, left, False)):
                if isinstance(operator, ast.Eq) and isinstance(other, ast.List) and other.elts:
                    found |= report_of(side, owner, bound)
                length = counted(side)
                if (length is not None and isinstance(other, ast.Constant)
                        and isinstance(other.value, int) and not isinstance(other.value, bool)
                        and asks_for_one(operator, other.value, first)):
                    found |= report_of(length, owner, bound)
        return found

    def credited(node: ast.AST, owner: str | None,
                 bound: dict[str, frozenset[str]]) -> set[str]:
        """Return the checks one expression of an assertion states reported a problem."""
        if isinstance(node, ast.Compare):
            return compared(node, owner, bound)
        if isinstance(node, ast.Subscript):
            return set(report_of(node.value, owner, bound))
        if (isinstance(node, ast.Call) and stated_name(node.func) == "any" and node.args
                and isinstance(node.args[0], (ast.GeneratorExp, ast.ListComp))):
            return {check for comprehension in node.args[0].generators
                    for check in report_of(comprehension.iter, owner, bound)}
        return set()

    def read(node: ast.AST, case: ast.AST | None, owner: str | None,
             bound: dict[str, frozenset[str]]) -> None:
        if isinstance(node, ast.ClassDef):
            owner = node.name
        if case is None and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            case, bound = node, dict(bound)
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            reported = report_of(node.value, owner, bound)
            if reported and isinstance(node.targets[0], ast.Name):
                bound[node.targets[0].id] = reported
        if isinstance(node, ast.Assert):
            driver = case.name if case is not None and case.name.startswith(A_CASE) else None
            for child in ast.walk(node.test):
                found = credited(child, owner, bound)
                if found:
                    carried.setdefault(driver, set()).update(found)
        for child in ast.iter_child_nodes(node):
            read(child, case, owner, bound)

    read(parsed(module), None, None, {})
    return tuple(Report(name=name, carried=frozenset(found)) for name, found in carried.items())


@dataclass(frozen=True)
class Exercised:
    """Which case of a suite drives each check group of a tool to report a problem, by pytest id.

    The gaps are the two a rejection has: a group no case drives to report anything is one whose
    findings a guide promises an operator and nothing reaches, and a group driven only from a
    shared helper or a row pytest numbers by position is one no row of a guide, no review of the
    module, and nobody reworking it next can cite. A group driven only by running the whole tool is
    reported as undriven: this reading follows the suite's calls to the check a group selects, and a
    run of the tool says which group found something only in the count it prints beside the name.
    """

    read: tuple[Group, ...]
    reports: tuple[Report, ...]

    def drivers(self, group: Group) -> tuple[str, ...]:
        """Return the named cases that drive one group to report a problem."""
        return tuple(dict.fromkeys(report.name for report in self.reports
                                   if report.name and group.check in report.carried))

    def undriven(self) -> tuple[Group, ...]:
        """Return the groups no case of the suite drives to report a problem."""
        return tuple(group for group in self.read
                     if not any(group.check in report.carried for report in self.reports))

    def positional(self) -> tuple[Group, ...]:
        """Return the groups driven only from a helper or a row pytest numbers by position."""
        return tuple(group for group in self.read
                     if any(group.check in report.carried for report in self.reports)
                     and not self.drivers(group))


def exercised(found: Iterable[Group], asserted: Iterable[Report]) -> Exercised:
    """Credit each registered check group to the cases that drove it to report a problem."""
    return Exercised(tuple(found), tuple(asserted))


def functions(module: str) -> dict[str, ast.AST]:
    """Return the module-level functions of one module, by the name a caller imports them under."""
    return {node.name: node for node in parsed(module).body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}


@dataclass(frozen=True)
class Definition:
    """One callable a module declares: its body, and the class declaring it where it is a method.

    The class is part of the name a call resolves to, because two classes of one module may declare
    a method under the same name and a call on `self` reaches the one its own class declares. A
    module-level function has no owner, and is named the way a caller imports it.
    """

    name: str
    owner: str | None
    node: ast.AST


def definitions(module: str) -> dict[str, Definition]:
    """Return every callable one module declares, by the name a call inside it resolves to.

    The module-level functions, named as a caller imports them, and the methods of each class,
    named `Class.method`. A reading that stopped at the module level would report every failure a
    method builds as one nothing reaches, which is wrong for a class a harness enters and runs: the
    work of such a class is in its methods, and each of them reaches the next through `self`.
    """
    found: dict[str, Definition] = {}
    for node in parsed(module).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found[node.name] = Definition(name=node.name, owner=None, node=node)
        elif isinstance(node, ast.ClassDef):
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    name = f"{node.name}.{child.name}"
                    found[name] = Definition(name=name, owner=node.name, node=child)
    return found


def called_name(func: ast.AST, owner: str | None) -> str | None:
    """Return the name a call made inside *owner* resolves to, where it states one.

    A call on `self` resolves to the method of the calling class, named the way `definitions` names
    one, and the module declares that name only where the class declares the method: `self.<name>()`
    answered by a base class names a method of another module, which this reading leaves out the way
    it leaves out every other call that crosses a module boundary. Any other call is resolved by the
    name it states, as a call through an imported module object states the name that module defines
    it under.
    """
    if (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
            and func.value.id == SELF):
        return f"{owner}.{func.attr}" if owner is not None else None
    return stated_name(func)


def called_names(definition: Definition, defined: Mapping[str, Definition]) -> set[str]:
    """Return the callables of its own module one definition reaches through a call it makes."""
    found = {called_name(node.func, definition.owner)
             for node in ast.walk(definition.node) if isinstance(node, ast.Call)}
    return {name for name in found if name in defined}


def reached(module: str, entry_points: Iterable[str]) -> dict[str, ast.AST]:
    """Return the callables of one module that one set of entry points can reach through calls.

    A helper module several routes share rejects more than any one route can run, so a guide held
    against the whole module would promise an operator failures their route cannot produce. What a
    route can produce is what the names it imports reach: those functions, the methods a class of
    the module reaches from them through `self`, and whatever either calls inside the same module.
    An entry point names a module-level function, or a method as `Class.method`.
    """
    defined = definitions(module)
    found: dict[str, ast.AST] = {}
    pending = [name for name in entry_points if name in defined]
    while pending:
        definition = defined[pending.pop()]
        if definition.name in found:
            continue
        found[definition.name] = definition.node
        pending.extend(name for name in called_names(definition, defined) if name not in found)
    return found


def self_calls(module: str) -> set[str]:
    """Return the method names one module calls on `self`, wherever in the module it calls them."""
    return {node.func.attr for node in ast.walk(parsed(module))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name) and node.func.value.id == SELF}


def abstract_methods(module: str, holder: str) -> set[str]:
    """Return the methods of one class of *module* that are left for a subclass to answer."""
    return {definition.node.name for definition in definitions(module).values()
            if definition.owner == holder
            and ABSTRACT in {stated_name(node) for node in definition.node.decorator_list}}


def declared_hooks(base: str, declaration: str = HOOKS) -> tuple[str, ...]:
    """Return the hooks a base class declares as the names it enters a subclass of itself through.

    Read off the declaration the base module binds rather than off the calls it makes on `self`,
    because a call does not say whether the name it reaches is an extension point or a step of the
    base's own: a reading that collected them all would offer a base-internal step as a hook, and a
    subclass that declared a method under that name would be read as a route entering there, which
    reports more as reachable than any route runs. A declaration built by a call, bound twice, or
    holding anything but a name is refused rather than read past, as is a name the base class does
    not both declare and dispatch to, because a declaration no longer answered by the source would
    otherwise keep naming an entry point the subclass is never entered at.
    """
    bound = [node.value for node in parsed(base).body
             if isinstance(node, (ast.Assign, ast.AnnAssign))
             and any(isinstance(target, ast.Name) and target.id == declaration
                     for target in (node.targets if isinstance(node, ast.Assign) else [node.target]))]
    assert len(bound) == 1, f"{base} must bind {declaration} to exactly one declaration of its hooks"
    assert isinstance(bound[0], ast.Tuple), (
        f"{base} must bind {declaration} to a tuple literal, so the hooks it declares are readable")
    names = [element.value if isinstance(element, ast.Constant) and isinstance(element.value, str)
             else None for element in bound[0].elts]
    assert None not in names, f"{base}: an entry of {declaration} is built rather than named"
    declared = {definition.node.name for definition in definitions(base).values()
                if definition.owner is not None}
    dispatched = self_calls(base)
    for name in names:
        assert name in declared, (
            f"{base} declares {name} in {declaration}, but no class of that module declares such a"
            f" method, so nothing enters a subclass there")
        assert name in dispatched, (
            f"{base} declares {name} in {declaration}, but never calls it on `self`, so a subclass"
            f" is not entered at it")
    return tuple(names)


def hook_entry_points(base: str, module: str, holder: str, declaration: str = HOOKS) -> set[str]:
    """Return the methods of one class a base class of another module enters it through.

    A verifier a harness runs is not called by name: the harness holds an instance of the class a
    contract names and awaits the base class's own entry point, which dispatches to the hooks that
    base declares. Those hooks are where the route enters the subclass, so reading them out of the
    base module is what keeps a per-route reading of such a class from resting on a method name a
    test spelled out, which renaming the hook would leave behind. A method the base declares no hook
    for is not an entry point: whatever reaches it does so from inside the class.
    """
    hooks = declared_hooks(base, declaration)
    return {name for name, definition in definitions(module).items()
            if definition.owner == holder and definition.node.name in hooks}


def imported_names(importer: str, module: str) -> set[str]:
    """Return the names one module imports from another, which is how a route enters it.

    A route reaches a shared helper through the verifier it runs, so the names that verifier
    imports absolutely are the entry points its own guide owes coverage for. A name reached by a
    relative import is not one of them: this reading identifies a module by the repository path a
    guide row names, and a relative import does not say which module that is.
    """
    dotted = module.removesuffix(".py").replace("/", ".")
    return {alias.name for node in ast.walk(parsed(importer))
            if isinstance(node, ast.ImportFrom) and node.module == dotted and not node.level
            for alias in node.names}


def command_entry_points(module: str) -> set[str]:
    """Return the functions one module's `__main__` guard calls, which is how a job runs it.

    A trusted driver is not imported by the verifier that scores it: it is shipped into the job and
    started as a command, so the name its own guard calls is the entry point a route reaches it
    through. Reading that out of the source is what keeps a per-route reading of such a module from
    resting on a name a test spelled out, which a renamed entry point would leave behind.
    """
    defined = functions(module)
    guards = [node for node in parsed(module).body
              if isinstance(node, ast.If) and "__main__" in string_literals(node.test)]
    return {stated_name(child.func) for guard in guards for node in guard.body
            for child in ast.walk(node) if isinstance(child, ast.Call)} & set(defined)


def dispatch_table(module: str, holder: str) -> ast.Dict:
    """Return the one module-level table *module* binds *holder* to.

    A table built by a call, or rebound a second time, is refused rather than read past: its entries
    are not in the source, so a reading cannot say what it selects, and one that passed over such a
    table would under-report what the module reaches while still passing.
    """
    bound = [node.value for node in parsed(module).body
             if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict)
             and any(isinstance(target, ast.Name) and target.id == holder
                     for target in node.targets)]
    assert len(bound) == 1, f"{module} must bind {holder} to exactly one dict literal"
    return bound[0]


def dispatched_names(module: str, holder: str) -> set[str]:
    """Return the helpers one module-level table of *module* selects among, by the name each has.

    A module may reach a helper through a table rather than through a call - the objective a curve
    driver recomputes is selected out of one by training kind - and a call-graph walk cannot see
    that, so a reading scoped to what an entry point calls would report the selected helpers as
    unreachable and the rows documenting them as stale. An entry built out of anything but a name is
    refused rather than read past: a table assembled at runtime hides what it selects, and a reading
    that passed over one would under-report what a route reaches while still passing. Only the names
    this module defines are returned, because a helper selected out of another module rejects there.
    """
    selected = {stated_name(value) for value in dispatch_table(module, holder).values}
    assert None not in selected, (
        f"{module}: an entry of {holder} is built rather than named, which hides what it selects")
    return selected & set(functions(module))


def reachable_rejections(module: str, entry_points: Iterable[str]) -> list[Rejection]:
    """Return the rejections of one module that one route's entry points can reach.

    This is what `coverage` is measured over for a shared module: read per module instead, a guide
    would owe rows for failures its route cannot produce, and a row quoting the fixed part of a
    message would be credited with the longer message of a branch only the other route runs.
    """
    return [rejection for node in reached(module, entry_points).values()
            for rejection in rejections_in(node)]


def raised_texts(module: str) -> list[str]:
    """Return the literals a `raise` statement of one module builds its message from."""
    return [text for rejection in rejections(module) for text in rejection.texts]


@dataclass(frozen=True)
class Shape:
    """One text a module interpolates a value into: the pieces it spells out, with `None` for a gap.

    A guide spelling a message out in full is making a claim about the whole text and not about any
    one literal of it, so the statement that builds it is read as a shape. What a guide may not
    differ from is the text the module spells; what stands in a gap is a value, which a guide is
    free to write as a placeholder or as the concrete one an operator will be holding.
    """

    pieces: tuple[str | None, ...]

    def fixed(self) -> tuple[str, ...]:
        """Return the pieces the module spells out, which are what a guide is held to."""
        return tuple(piece for piece in self.pieces if piece is not None)

    def spells(self, text: str) -> bool:
        """Say whether one text is this shape with something standing in each of its gaps."""
        pattern = "".join(r"\s*.*?\s*" if piece is None else re.escape(piece.strip())
                          for piece in self.pieces)
        return re.fullmatch(pattern, text, re.DOTALL) is not None


def shapes(module: str) -> list[Shape]:
    """Return the shape of every text one module interpolates a value into.

    Read over the whole module rather than over its `raise` statements, because a guide spells out
    a failure the module records as readily as one it raises, and which of the two it is already has
    a reading of its own: this one only asks whether the module still spells the text that way.
    """
    found: list[Shape] = []
    for node in ast.walk(parsed(module)):
        if not isinstance(node, ast.JoinedStr):
            continue
        found.append(Shape(tuple(
            part.value if isinstance(part, ast.Constant) and isinstance(part.value, str) else None
            for part in node.values)))
    return found


def names_artifact(token: str) -> bool:
    """Say whether one quoted token of a guide names a file or directory a run produces.

    A fix quotes fields, flags, constants and messages beside the artifacts it sends an operator to,
    so what is read as an artifact is stated rather than guessed: a path inside the job or the
    trial, a directory, or a file carrying one of the extensions this reading covers. A token
    naming a path of the repository itself is left out, because it is in the checkout for anyone to
    open and the repository's own link check already holds it.
    """
    if not token or any(character.isspace() for character in token):
        return False
    if token.startswith("/"):
        return True
    if (ROOT / token).exists():
        return False
    return token.endswith("/") or token.endswith(ARTIFACT_SUFFIX)


@lru_cache(maxsize=1)
def published_file_names() -> frozenset[str]:
    """Return the name under which the checkout publishes each of its files, however deep it sits.

    A page quotes a file of the tree with no path around it as readily as it quotes one a run
    leaves - the `launch.sh` a task ships, the receipt an evidence directory freezes - and the two
    read alike, so the index is consulted for the name itself. Reading the index rather than the
    worktree is what keeps a compiled contract on the artifact side: `verifier-config.json` and the
    rest of what the compiler writes stay untracked by design, and a page naming one is naming what
    a build or a run put there.

    Only the name is matched, not where the file sits, so a name the harness leaves beside a trial
    is unread too wherever some asset of the tree carries it - `config.json` names both the record
    a Harbor job is started from and the model configuration each SOL evidence directory freezes.
    Such a sentence is then held by nothing, as it was before this reading existed; the alternative
    is reporting the pages that correctly name a file this repository ships.
    """
    return frozenset(PurePosixPath(name).name for name in Repo.from_git(ROOT).tracked)


def names_run_artifact(token: str) -> bool:
    """Say whether one quoted token of a guide's sentence names a file or directory a run leaves.

    A sentence quotes a great deal more than the fix of a failure row does - the engine tree inside
    an image, the run root the harness creates, the task tree a candidate packs a submission from -
    and none of those is written by a route, so prose is read more narrowly than a fix: a file of a
    kind this reading covers, or a directory, named where the run puts it. What places a name in a
    run's tree is the token itself: an absolute path, a segment only the run can fill in, or, for a
    file, standing alone, since a file named with no path around it is named by the name its receipt
    carries - unless the checkout publishes a file of that name, which a page quotes the same way
    and which no route has any reason to write, as `published_file_names` explains. A relative path
    of two segments or more names a tree the guide is describing - a task, the payloads a bundle
    ships - and a directory of the repository is left out as `names_artifact` leaves one out,
    including where the guide writes a placeholder for the task inside it.
    """
    if not names_artifact(token) or not token.endswith(("/", *ARTIFACT_SUFFIX)):
        return False
    segments = [segment for segment in token.split("/") if segment]
    if not segments or (ROOT / segments[0]).is_dir():
        return False
    placed = token.startswith("/") or any(PLACEHOLDER.fullmatch(part) for part in segments)
    if token.endswith("/"):
        return placed
    return placed or (len(segments) == 1 and segments[0] not in published_file_names())


def path_segments(token: str) -> tuple[str, ...]:
    """Return the segments of one documented path that a module has to have named.

    A path is held segment by segment, because a run assembles one a directory at a time and a
    guide writes the whole of it. A segment that is only a placeholder is dropped: it stands for a
    directory the run names after a trial or a branch, which no module spells.
    """
    return tuple(segment for segment in token.split("/")
                 if segment and not PLACEHOLDER.fullmatch(segment))


@dataclass(frozen=True)
class Segment:
    """One path segment a module writes: the text it spells, with `None` where it interpolates.

    An artifact is named partly by the module and partly by the run - the rank, the branch a trial
    is scoring, the tag a driver was dispatched under - so a segment is read the way a message is
    read as a shape. What a guide is held to is the text the module spells; what stands in a gap is
    a value, which a guide may write as a placeholder or as the concrete one an operator will have.
    """

    pieces: tuple[str | None, ...]

    def fixed(self) -> str:
        """Return the text the module spells, which is what makes this segment a name at all."""
        return "".join(piece for piece in self.pieces if piece is not None)

    def names(self, segment: str) -> bool:
        """Say whether one segment of a documented path is this one with a value in each gap."""
        pattern = "".join(STANDS_IN if piece is None else re.escape(piece) for piece in self.pieces)
        return re.fullmatch(pattern, segment) is not None

    def compound(self) -> bool:
        """Say whether this segment is a name assembled from parts rather than one bare word.

        A module spells a great deal besides the paths it writes - the keys of a record, the labels
        a status takes - and a bare word is as likely to be one of those as to be a name, so it
        answers only for the segment it is written as. A segment put together from parts, by a gap
        the run fills in or by the separator a tag is joined with, is specific enough that spelling
        it is evidence, which is what a stem has to be before text another module appends to it may
        be read as completing a name.
        """
        return any(piece is None for piece in self.pieces) or any(
            joiner in self.fixed() for joiner in JOINERS)


def written_segments(module: str) -> set[Segment]:
    """Return every path segment one module writes, read off its literals and its f-strings.

    Which call writes a name is not what a row's reader needs: the claim a fix makes is that the
    name is still one the run produces, so the whole module is read. Splitting on `/` is what lets
    a path assembled one directory at a time be read beside one written whole, and a segment whose
    spelled text carries no name at all is dropped for the reason given at `A_NAME`.

    The text beside a gap is read only as part of the segment holding it, never on its own: the
    chunk an f-string spells next to what the run fills in is not a name the module writes, and
    reading it as one would let a documented `rank.log` be answered by code that only ever writes
    `rank-{n}.log`.
    """
    found: set[Segment] = set()

    def keep(pieces: list[str | None]) -> None:
        segment = Segment(tuple(pieces))
        if pieces and A_NAME.search(segment.fixed()):
            found.add(segment)

    tree = parsed(module)
    interpolated = {id(part) for node in ast.walk(tree) if isinstance(node, ast.JoinedStr)
                    for part in node.values}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in interpolated:
                continue
            for piece in node.value.split("/"):
                keep([piece])
        elif isinstance(node, ast.JoinedStr):
            pieces: list[str | None] = []
            for part in node.values:
                if not (isinstance(part, ast.Constant) and isinstance(part.value, str)):
                    pieces.append(None)
                    continue
                for index, chunk in enumerate(part.value.split("/")):
                    if index:
                        keep(pieces)
                        pieces = []
                    if chunk:
                        pieces.append(chunk)
            keep(pieces)
    return found


@dataclass(frozen=True)
class ArtifactNames:
    """The names a set of modules writes, and the text one of them appends to a name another chose.

    A run names its artifacts in two steps often enough that reading only the first would report a
    documented file as missing: a driver decides a tag, and the helper shipping its log appends the
    extension. The composition is kept apart from the segments themselves, so that what it may add
    is an extension and nothing more, and what it may extend is a name a module assembled rather
    than any word one happens to spell.
    """

    written: frozenset[Segment]
    appended: frozenset[str]

    def names(self, segment: str) -> bool:
        """Say whether some module writes this segment, whole or as a stem another one extends.

        A stem has to be a compound name for the reason given at `Segment.compound`: every bare
        word a module spells would otherwise answer for a file of that word's name under each
        extension some helper appends, and a module spells many words that name nothing.
        """
        if any(found.names(segment) for found in self.written):
            return True
        return any(stem and stem != segment
                   and any(found.compound() and found.names(stem) for found in self.written)
                   for stem in (segment.removesuffix(suffix) for suffix in self.appended))

    def unwritten(self, token: str) -> tuple[str, ...]:
        """Return the segments of one documented path that no module of the set writes."""
        return tuple(segment for segment in path_segments(token) if not self.names(segment))


def artifact_names(modules: Iterable[str]) -> ArtifactNames:
    """Read the file and directory names one set of modules can put in a run's tree.

    The modules are passed in rather than collected here, because which code names a file of a run
    is a fact about the route being documented: a name resolved against the whole repository would
    let a tool or a fixture answer for a file the run never writes.
    """
    written = frozenset(segment for module in modules for segment in written_segments(module))
    return ArtifactNames(written, frozenset(
        segment.fixed() for segment in written
        if segment.pieces[0] is None and len(segment.pieces) > 1
        and all(piece is not None for piece in segment.pieces[1:])
        and APPENDED_TEXT.fullmatch(segment.fixed())
        and segment.fixed().endswith(ARTIFACT_SUFFIX)))


@dataclass(frozen=True)
class Spelled:
    """The bare words one module still spells, and the key families it names by prefix.

    A family is kept apart from the words themselves because it answers for keys the module never
    writes out: what it states is that the module handles every key under a prefix, so a guide may
    name a member the code has no literal for. Only a literal that is nothing but a prefix opens
    one, for the reason given at `A_FAMILY`.
    """

    words: frozenset[str]
    families: frozenset[str]

    def spells(self, word: str) -> bool:
        """Say whether the module writes this word itself or names the family it belongs to."""
        return word in self.words or any(word.startswith(family) for family in self.families)


def word_spellings(module: str) -> Spelled:
    """Read every bare word one module spells: in a text it builds, or as a name it binds or reads.

    Where in the module the word is spelled is not what a fix claims. A row sends an operator to a
    key with the sentence "the contract sets `launch_env`", and what has to stay true of that is
    that the module still works in terms of that word - as a literal it subscripts a block with, as
    the attribute of a contract it reads, as the parameter it takes the value under - not that any
    one statement spells it. The whole module is therefore read, the same stance `written_segments`
    takes to a name: a word a module only binds locally answers, which under-reports a key that has
    been renamed everywhere but there, and under-reporting is the direction these readings fail in.

    What is read of a literal is the whole of it, for the reason given at `A_WORD`: a word cut out of
    a sentence the module renders or out of a command line it runs is not the module working in terms
    of that word. A program such a line does run is held by `commands_run` instead, which states what
    it is rather than crediting whoever happened to write it down.
    """
    words: set[str] = set()
    families: set[str] = set()
    for node in ast.walk(parsed(module)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if A_WORD.fullmatch(node.value):
                words.add(node.value)
            if A_FAMILY.fullmatch(node.value):
                families.add(node.value)
        elif isinstance(node, ast.Attribute):
            words.add(node.attr)
        elif isinstance(node, ast.Name):
            words.add(node.id)
        elif isinstance(node, ast.arg):
            words.add(node.arg)
        elif isinstance(node, ast.keyword) and node.arg is not None:
            words.add(node.arg)
        elif isinstance(node, (ast.AsyncFunctionDef, ast.ClassDef, ast.FunctionDef)):
            words.add(node.name)
    return Spelled(frozenset(words), frozenset(families))


def every_binding(tree: ast.Module) -> dict[str, tuple[ast.AST, ...]]:
    """Return every expression the module binds to a plain name, gathered over all of its scopes.

    A command line is assembled in the function that runs it, so the bindings of the module alone
    would reach none of them. A name two scopes bind differently keeps both expressions and is
    therefore followed nowhere, the way `bound_values` already treats a name bound twice: which of
    the two lines runs is a question about the branch rather than about the module.
    """
    found: dict[str, list[ast.AST]] = {}
    scopes = [tree, *(node for node in ast.walk(tree)
                      if isinstance(node, (ast.AsyncFunctionDef, ast.ClassDef, ast.FunctionDef)))]
    for scope in scopes:
        for name, values in bound_values(scope).items():
            found.setdefault(name, []).extend(values)
    return {name: tuple(values) for name, values in found.items()}


def run_line(tree: ast.Module, node: ast.AST, seen: frozenset[str] = frozenset()) -> str | None:
    """Return the line one call is handed, with a gap wherever it interpolates a value.

    A line built beside the call and handed over under a name is the same line, so a binding is
    followed the way every other reading here follows one. An argument vector is read as its first
    element, which is the program such a call runs, and a line this reading cannot resolve - built in
    a comprehension, returned by a helper, decided by a branch - is reported as no line at all rather
    than as the pieces around what it could not follow.
    """
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.JoinedStr):
        pieces = [run_line(tree, value, seen) for value in node.values]
        return "".join(A_GAP if piece is None else piece for piece in pieces)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        pieces = [run_line(tree, node.left, seen), run_line(tree, node.right, seen)]
        return "".join(A_GAP if piece is None else piece for piece in pieces)
    if isinstance(node, (ast.List, ast.Tuple)):
        return run_line(tree, node.elts[0], seen) if node.elts else None
    if isinstance(node, ast.Name) and node.id not in seen:
        bound = every_binding(tree).get(node.id, ())
        if len(bound) == 1:
            return run_line(tree, bound[0], seen | {node.id})
    return None


def commands_run(module: str) -> frozenset[str]:
    """Read every program one module runs: the word in command position of each line it executes.

    Not every bare word a fix quotes is a key. A row explains a bundle that would not extract by the
    stream `tar` or `sha256sum` wrote, and what has to stay true of that sentence is not that some
    module spells those words - a sentence of this module's own would spell them just as well - but
    that the run really executes those programs, so that the operator reading the quoted stream is
    reading the output of the command the row named. The line is therefore read off the call that
    runs it, and only the words a shell would take as the program are credited, per `RUNS_A_PROGRAM`.
    """
    tree = parsed(module)
    found: set[str] = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and node.args and isinstance(node.func, ast.Attribute)
                and node.func.attr in RUNS_A_LINE):
            continue
        line = run_line(tree, node.args[0])
        if line is not None:
            found.update(RUNS_A_PROGRAM.findall(line))
    return frozenset(found) - SHELL_CONTROL


@dataclass(frozen=True)
class Receipt:
    """The keys one module writes into the record of one schema, and the literals each key takes.

    A record rewritten when the work it describes ends carries a different set of keys depending on
    how that work ended, so what a field table owes rows for is the union over every path rather
    than the keys of any one record. Reading the writer states that union without having to drive
    the paths, which is what lets a table be held in both directions at once: a key no row lists is
    undocumented, and a row listing a key nothing writes is stale.

    The two halves are kept apart because a record written twice states one thing while it is open
    and another once it is over: a status it only **declares** describes a record still being
    written, and the ones it is **updated** to are the terminal set a guide lists.
    """

    schema: str
    declared: dict[str, tuple[str, ...]]
    updated: dict[str, tuple[str, ...]]

    def fields(self) -> frozenset[str]:
        """Return every key the record can carry, on any path."""
        return frozenset(self.declared) | frozenset(self.updated)

    def only_declared(self, field: str) -> frozenset[str]:
        """Return every value one key is first written with and no later statement updates it to.

        For a record rewritten when the work it describes ends, this is what that record states
        while the work is still running, which is the shape an operator reads from an unfinished
        trial. A record written once states its whole verdict here instead, so the two halves are
        named after the statements they are read off rather than after a stage of the work.
        """
        return frozenset(self.declared.get(field, ())) - self.updated_to(field)

    def updated_to(self, field: str) -> frozenset[str]:
        """Return every value one key is updated to after the record was first written."""
        return frozenset(self.updated.get(field, ()))

    def literals(self, field: str) -> frozenset[str]:
        """Return every value one key of the record can be written with, on any path."""
        return self.only_declared(field) | self.updated_to(field)


def declares_schema(node: ast.Dict, schema: str) -> bool:
    """Say whether one dict literal is the record of one schema, which it names in a `schema` key."""
    return any(isinstance(key, ast.Constant) and key.value == "schema"
               and isinstance(value, ast.Constant) and value.value == schema
               for key, value in zip(node.keys, node.values))


def literal_keys(node: ast.Dict) -> dict[str, tuple[str, ...]]:
    """Return the string keys of one dict literal, each with the texts its value is built from."""
    return {key.value: tuple(string_literals(value))
            for key, value in zip(node.keys, node.values)
            if isinstance(key, ast.Constant) and isinstance(key.value, str)}


def owning_scope(tree: ast.AST, node: ast.AST) -> ast.AST:
    """Return the innermost function one node sits in, or the module when it sits at module level."""
    scopes = [child for child in ast.walk(tree)
              if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
              and any(found is node for found in ast.walk(child))]
    for scope in scopes:
        if not any(other is not scope and any(found is other for found in ast.walk(scope))
                   for other in scopes):
            return scope
    return tree


def receipt(module: str, schema: str) -> Receipt:
    """Return the record one module writes under one schema, read off the statements that build it.

    The literal naming the schema is the record as it is first written. Where that literal is bound
    to a name, every later `update` of that name and every key assigned into it write the same
    record, so those keys belong to it too - that is how a receipt rewritten at the end of the work
    reaches its full set of fields. Those statements are read inside the scope that builds the
    record rather than across the module, because a module writing two receipts commonly binds both
    to the same name and the fields of one are not the fields of the other. A `**` splat and a
    positional mapping are refused rather than read past: the keys they write are not in the
    source, and a reading that skipped one would under-report the fields a guide owes rows for
    while still passing.
    """
    tree = parsed(module)
    literals = [node for node in ast.walk(tree)
                if isinstance(node, ast.Dict) and declares_schema(node, schema)]
    assert len(literals) == 1, f"{module} must build the {schema} record in exactly one literal"
    literal = literals[0]
    assert all(key is not None for key in literal.keys), (
        f"{module}: a splat in the {schema} literal hides the keys it writes")
    scope = owning_scope(tree, literal)
    holders = {target.id for node in ast.walk(scope)
               if isinstance(node, ast.Assign) and node.value is literal
               for target in node.targets if isinstance(target, ast.Name)}
    updated: dict[str, list[str]] = {}
    for node in ast.walk(scope):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "update" and stated_name(node.func.value) in holders):
            assert not node.args and all(keyword.arg for keyword in node.keywords), (
                f"{module}: an update of the {schema} record hides the keys it writes")
            for keyword in node.keywords:
                updated.setdefault(keyword.arg, []).extend(string_literals(keyword.value))
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (isinstance(target, ast.Subscript) and stated_name(target.value) in holders
                        and isinstance(target.slice, ast.Constant)
                        and isinstance(target.slice.value, str)):
                    updated.setdefault(target.slice.value, []).extend(string_literals(node.value))
    return Receipt(schema, literal_keys(literal),
                   {key: tuple(texts) for key, texts in updated.items()})


@dataclass(frozen=True)
class Phase:
    """One phase a route opens: the label its receipt carries and the budget the call is given.

    The label is rendered with every interpolation replaced by the name it is read off, because a
    route that opens one phase per branch spells it `f"{profile.name}-driver"` while a guide
    documents the family as `<profile>-driver`. It is None where the function opening the phase
    takes the label as a parameter: the receipt then carries whatever a caller named it, which no
    reading of that one module can say, so the phase is reported against the function that opens it
    and a guide is held at the calls reaching it instead. The budget is read as the tokens an
    operator can act on - a number of seconds, or the last name of the field the call passes - so a
    guide that names the contract field where the code reads it off a local block still answers for
    it, and an empty set is a phase that inherits the deadline of the one it is nested in.

    A cleanup phase is recorded as one because its budget is the whole of what it has: it takes no
    deadline from the phase it sits inside, which is what lets a teardown run after the deadline
    above it has already passed.
    """

    label: str | None
    budget: frozenset[int | str]
    directory: str
    lineno: int
    opener: str
    cleanup: bool = False


def opens_cleanup(node: ast.Call) -> bool:
    """Say whether one `phase(...)` call opens a cleanup phase, which takes no deadline from above.

    The flag is read as the literal it is passed. Read as present-or-absent instead, a call handing
    it a value decided at run time would be reported as a cleanup phase on both paths, and a guide
    would state a fresh budget for a phase that may have inherited one already spent.
    """
    for keyword in node.keywords:
        if keyword.arg != "cleanup":
            continue
        assert isinstance(keyword.value, ast.Constant) and isinstance(keyword.value.value, bool), (
            f"a cleanup flag built from no literal: {ast.unparse(node)}")
        return keyword.value.value
    return False


def taken_parameters(scope: ast.AST) -> frozenset[str]:
    """Return every name one function takes as a parameter, which is a name its caller binds."""
    if not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return frozenset()
    taken = [*scope.args.posonlyargs, *scope.args.args, *scope.args.kwonlyargs,
             scope.args.vararg, scope.args.kwarg]
    return frozenset(argument.arg for argument in taken if argument is not None)


def phase_label(node: ast.AST, scope: ast.AST) -> str | None:
    """Render the label one `phase(...)` call writes, each interpolation as the name behind it.

    A label the scope opening the phase takes as a parameter is returned as None rather than
    rendered, because the receipt carries whatever its caller passed. A label assembled out of
    anything else is refused rather than skipped: a phase a reading cannot name at all is one a
    guide could stop documenting without any table going stale.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and node.id in taken_parameters(scope):
        return None
    assert isinstance(node, ast.JoinedStr), f"a phase label built from no text: {ast.unparse(node)}"
    pieces: list[str] = []
    for part in node.values:
        if isinstance(part, ast.Constant) and isinstance(part.value, str):
            pieces.append(part.value)
            continue
        names = [child.id for child in ast.walk(part) if isinstance(child, ast.Name)]
        assert len(names) == 1, f"a phase label naming no one thing: {ast.unparse(node)}"
        pieces.append(f"<{names[0]}>")
    return "".join(pieces)


def phase_budget(node: ast.AST) -> frozenset[int | str]:
    """Return the tokens one phase budget is spelled with: its numbers and the fields it reads.

    Only the last name of a field path is kept, because where the budget comes from is what a guide
    documents and the local block a call reads it off is not: `network.timeout_sec` and the
    contract's `network_preflight.timeout_sec` are the same budget. A budget assembled out of
    anything else is refused, so a table cannot be held against a number nothing states.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return frozenset({int(node.value)})
    if isinstance(node, ast.Name):
        return frozenset({node.id})
    if isinstance(node, ast.Attribute):
        return frozenset({node.attr})
    if isinstance(node, ast.BinOp):
        return phase_budget(node.left) | phase_budget(node.right)
    raise AssertionError(f"a phase budget no table could name: {ast.unparse(node)}")


def phases(module: str) -> list[Phase]:
    """Return every phase one module opens, read off the `phase(...)` calls it makes.

    A budget handed over by keyword is refused rather than read past, because a reading that missed
    one would report an unbounded phase and let a table claiming a deadline pass as current.
    """
    tree = parsed(module)
    found: list[Phase] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and stated_name(node.func) == "phase"):
            continue
        assert len(node.args) >= 2, (
            f"{module}:{node.lineno}: a phase opened without a receipt directory and a label")
        assert all(keyword.arg == "cleanup" for keyword in node.keywords), (
            f"{module}:{node.lineno}: a phase budget passed by keyword hides the deadline it sets")
        scope = owning_scope(tree, node)
        found.append(Phase(
            phase_label(node.args[1], scope),
            phase_budget(node.args[2]) if len(node.args) > 2 else frozenset(),
            ast.unparse(node.args[0]),
            node.lineno,
            getattr(scope, "name", ""),
            opens_cleanup(node),
        ))
    return found


def opened_phases(modules: Iterable[str]) -> dict[str, tuple[Phase, ...]]:
    """Return the phases a set of modules opens, grouped by the label each receipt is recorded under.

    A guide shared by the whole verification tree names a phase of whichever route writes it, so the
    sentence naming one is held against every module rather than against any single route's own.
    A phase opened under a label its caller passes is left out: no reading of the module defining it
    can say what a receipt of it carries, and the guide of each route already holds the call sites
    of such a helper to a row of their own.
    """
    found: dict[str, list[Phase]] = {}
    for module in modules:
        for opened in phases(module):
            if opened.label is not None:
                found.setdefault(opened.label, []).append(opened)
    return {label: tuple(group) for label, group in found.items()}


def calls_to(module: str, name: str) -> tuple[int, ...]:
    """Return the line of every call one module makes to one name, bare or through an attribute.

    A phase opened under a label its caller passes is owed a row by whoever opens it, so the
    modules of a route are read this way for the calls that reach such a helper: the module
    defining it cannot say what any of them named the phase.
    """
    return tuple(node.lineno for node in ast.walk(parsed(module))
                 if isinstance(node, ast.Call) and stated_name(node.func) == name)


def every_function(module: str) -> dict[str, ast.AST]:
    """Return every function one module defines, nested ones included, by the name it is bound to.

    A route carries work into a phase through a function defined inside the one that opens it - a
    teardown shielded in a `finally`, a branch handed to a service watch - so a walk that only knew
    the module-level functions would stop at the statement handing one over. A name defined twice is
    refused: a reading could not then say which body a call reaches, and placing a phase under the
    wrong one of two would state a deadline the run never had.
    """
    found: dict[str, ast.AST] = {}
    for node in ast.walk(parsed(module)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            assert node.name not in found, (
                f"{module} defines {node.name} twice, so no reading can say which one a call reaches")
            found[node.name] = node
    return found


def handed_name(node: ast.AST) -> str | None:
    """Return the name one expression hands work to: the call it makes, or the function it passes on.

    A function passed by name is handed work exactly as one that is called, because whatever it is
    passed to calls it: the phases open where the name is handed over are the phases that enclose
    the work it does, which is why both shapes are read the same way.
    """
    if isinstance(node, ast.Call):
        return stated_name(node.func)
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
        return node.id
    return None


@dataclass(frozen=True)
class Step:
    """One thing a function body does that placing a phase depends on: it opens a phase, or it hands
    work to a name that may open one. Exactly one of the two is stated.

    The phases of this body that enclose the step are carried with it, and `rooted` says that chain
    is the whole of it rather than the end of a longer one: a cleanup phase takes no deadline from
    the phase it sits inside, so neither it nor anything it encloses inherits from above it.
    """

    phase: str | None
    handed: str | None
    stack: tuple[str, ...]
    rooted: bool
    lineno: int


def steps(scope: ast.AST) -> list[Step]:
    """Return what one function body does, each step with the phases of that body enclosing it.

    A nested function is walked where its name is handed over rather than where it is defined,
    because a body carried out of the scope defining it runs under whatever encloses the call that
    carries it: a `def` in a `finally` says nothing about the phases open when it is awaited. A
    lambda is walked in place instead, having no name to be handed over by, so the call it wraps
    belongs to the statement around it.

    The arguments of a `phase(...)` call are placed outside the phase it opens, because they are
    evaluated before it opens. A label its caller names is refused rather than placed: the chain
    would be reported for a phase this reading cannot name, which is what `phases` reports to a
    guide as a row owed by the call sites instead.
    """
    found: list[Step] = []

    def walk(node: ast.AST, stack: tuple[str, ...], rooted: bool) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return
        if isinstance(node, (ast.With, ast.AsyncWith)):
            inner, under = stack, rooted
            for item in node.items:
                opener = item.context_expr
                if not (isinstance(opener, ast.Call) and stated_name(opener.func) == "phase"):
                    walk(opener, stack, rooted)
                    continue
                for argument in [*opener.args, *(word.value for word in opener.keywords)]:
                    walk(argument, inner, under)
                label = phase_label(opener.args[1], scope)
                assert label is not None, (
                    f"line {opener.lineno}: a phase under a label its caller names has no chain this "
                    "reading could state")
                cleanup = opens_cleanup(opener)
                found.append(Step(label, None, () if cleanup else inner, cleanup or under,
                                  opener.lineno))
                inner, under = ((label,), True) if cleanup else (inner + (label,), under)
            for statement in node.body:
                walk(statement, inner, under)
            return
        name = handed_name(node)
        if name is not None and name != "phase":
            found.append(Step(None, name, stack, rooted, node.lineno))
        for child in ast.iter_child_nodes(node):
            walk(child, stack, rooted)

    for statement in getattr(scope, "body", []):
        walk(statement, (), False)
    return found


@dataclass(frozen=True)
class Nesting:
    """The phases one route opens, each with the chain of phases enclosing it, and every name it
    hands work to, with the chains it is handed under.

    Nesting is what decides how long a phase really has: it inherits the deadline of the phase it is
    nested in and can only shorten it, so a budget read off a table is the most that phase can get
    and not what it got. A chain is kept rather than only the phase directly above, so a route that
    opens a phase around a call and the next one two functions deeper is read as what it is.

    The handoffs are part of the reading because a route crosses modules: the phase every phase of a
    run is nested in is opened by the base class around the call into the verifier it grades, so the
    chain that verifier is walked from is read off that call rather than spelled out by a test.
    """

    enclosing: dict[str, tuple[str, ...]]
    handed: dict[str, frozenset[tuple[str, ...]]]

    def parent(self, label: str) -> str | None:
        """Return the phase one phase is nested in, or None when it inherits from nothing.

        Only the phase directly above is returned, because that is what one row of a table can
        state; the rest of the chain follows from the rows of the phases named that way.
        """
        chain = self.enclosing[label]
        return chain[-1] if chain else None

    def parents(self) -> dict[str, str | None]:
        """Return the phase each phase of the route is nested in, by label."""
        return {label: self.parent(label) for label in self.enclosing}


def nesting(module: str, entry: str, enclosing: tuple[str, ...] = ()) -> Nesting:
    """Return what one module opens inside what, by walking the calls one entry point makes.

    Which phase encloses which is not syntax alone - a route opens a phase around a call and the
    phase inside it is opened two functions deeper - so the chain of a label is read by walking from
    the entry point and carrying the phases open at each call. A call into another module is not
    followed: a guide is held at the phases of its own route, and a module that opened one of its
    own would have to be read as part of that route instead.

    A label reached under two different chains is refused rather than reported as either, because
    its deadline then depends on who called it and no single row could state it. A phase of a
    function the walk does reach but opens outside a `with` statement is refused for the same
    reason: there is no body to place under it.
    """
    defined = every_function(module)
    assert entry in defined, f"{module} defines no {entry} for a route to be read from"
    opened: dict[str, set[tuple[str, ...]]] = {}
    passed: dict[str, set[tuple[str, ...]]] = {}
    placed: set[int] = set()
    walked: set[tuple[str, tuple[str, ...]]] = set()
    pending = [(entry, enclosing)]
    while pending:
        name, stack = pending.pop()
        if (name, stack) in walked:
            continue
        walked.add((name, stack))
        for step in steps(defined[name]):
            chain = step.stack if step.rooted else stack + step.stack
            if step.phase is not None:
                opened.setdefault(step.phase, set()).add(chain)
                placed.add(step.lineno)
                continue
            passed.setdefault(str(step.handed), set()).add(chain)
            if step.handed in defined:
                pending.append((step.handed, chain))
    reached = {name for name, _ in walked}
    missed = sorted(found.lineno for found in phases(module)
                    if found.opener in reached and found.lineno not in placed)
    assert not missed, (
        f"{module}: a phase opened outside a `with` statement has no body to place under it: {missed}")
    ambiguous = {label: sorted(chains) for label, chains in opened.items() if len(chains) > 1}
    assert not ambiguous, (
        f"{module}: a phase whose enclosing phases depend on who called it: {ambiguous}")
    return Nesting({label: next(iter(chains)) for label, chains in opened.items()},
                   {name: frozenset(chains) for name, chains in passed.items()})


def own_nodes(scope: ast.AST) -> Iterable[ast.AST]:
    """Walk the nodes of one scope, stopping at a nested function so its names stay its own.

    A name bound inside a function defined in another is not one the outer function reads, so a walk
    that descended into it would resolve a value through a binding the outer scope never sees.
    """
    for child in ast.iter_child_nodes(scope):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        yield child
        yield from own_nodes(child)


def bound_values(scope: ast.AST) -> dict[str, tuple[ast.AST, ...]]:
    """Return every expression one scope binds to a plain name, by the name it binds it to.

    Only an assignment to a single name is read. A tuple unpacking, an augmented assignment, and a
    loop or `with` target bind a value no figure can be followed out of anyway, and a name bound
    twice keeps both expressions, because a value a branch decides is arrived at either way.
    """
    found: dict[str, list[ast.AST]] = {}
    for node in own_nodes(scope):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    found.setdefault(target.id, []).append(node.value)
        elif (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
                and node.value is not None):
            found.setdefault(node.target.id, []).append(node.value)
    return {name: tuple(values) for name, values in found.items()}


def enclosing_scopes(tree: ast.AST, node: ast.AST) -> tuple[ast.AST, ...]:
    """Return the functions one node sits in, innermost first, ending at the module itself.

    Containment orders them: a function defined inside another is a part of it and so holds fewer
    nodes, which lets a name be resolved against the innermost scope binding it, as the interpreter
    resolves it.
    """
    scopes = [child for child in ast.walk(tree)
              if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
              and any(found is node for found in ast.walk(child))]
    scopes.sort(key=lambda scope: sum(1 for _ in ast.walk(scope)))
    return (*scopes, tree)


def budget_figures(module: str) -> dict[str, frozenset[int]]:
    """Return the figures each phase of one module arrives at its budget with, by the label it opens.

    A table states a budget as the token the call passes and explains beside it how that number is
    arrived at - a floor, a multiplier, a ceiling - none of which is the token, so `phase_budget()`
    leaves every one of them out. They are read here instead, by following the budget expression the
    way the interpreter reaches a number: a name through what the scope opening the phase, or the
    module, binds to it; a call the module defines through what it returns; a call that combines
    numbers through what it is handed. Anything else contributes no figure - a contract field, an
    estimate a platform answers with, a comprehension over the contract - which is what lets a row
    state in words the part of a derivation no number of the module fixes.

    A value this reading cannot follow contributes nothing rather than being refused, so a derivation
    moved behind a call into another module turns the row stating its figures red instead of passing
    unread. The reverse is the limit of the reading: a figure introduced somewhere it cannot follow
    is one no row is held to state. A phase opened under a label its caller passes is left out for
    the reason `opened_phases()` leaves it out, and two calls opening one label are read together,
    since a run reaching either is bounded by the figures of both.
    """
    tree = parsed(module)
    defined = every_function(module)

    def through(node: ast.AST, scopes: tuple[ast.AST, ...], seen: frozenset[str]) -> frozenset[int]:
        if isinstance(node, ast.Constant):
            value = node.value
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return frozenset()
            return frozenset({int(value)})
        if isinstance(node, ast.UnaryOp):
            return through(node.operand, scopes, seen)
        if isinstance(node, (ast.Await, ast.Starred)):
            return through(node.value, scopes, seen)
        if isinstance(node, ast.BinOp):
            return through(node.left, scopes, seen) | through(node.right, scopes, seen)
        if isinstance(node, ast.IfExp):
            return through(node.body, scopes, seen) | through(node.orelse, scopes, seen)
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return frozenset().union(*[through(element, scopes, seen) for element in node.elts])
        if isinstance(node, ast.Name):
            if node.id in seen:
                return frozenset()
            for depth, scope in enumerate(scopes):
                bound = bound_values(scope).get(node.id)
                if bound:
                    return frozenset().union(*[through(value, scopes[depth:], seen | {node.id})
                                               for value in bound])
            return frozenset()
        if isinstance(node, ast.Call):
            name = stated_name(node.func)
            if name in defined and name not in seen:
                body = defined[name]
                return frozenset().union(*[through(found.value, (body, tree), seen | {name})
                                           for found in own_nodes(body)
                                           if isinstance(found, ast.Return)
                                           and found.value is not None])
            if name in COMBINING_CALLS:
                return frozenset().union(*[through(argument, scopes, seen)
                                           for argument in node.args])
        return frozenset()

    found: dict[str, frozenset[int]] = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and stated_name(node.func) == "phase"
                and len(node.args) > 1):
            continue
        label = phase_label(node.args[1], owning_scope(tree, node))
        if label is None:
            continue
        arrived = (through(node.args[2], enclosing_scopes(tree, node), frozenset())
                   if len(node.args) > 2 else frozenset())
        found[label] = found.get(label, frozenset()) | arrived
    return found


def stated_budget(cell: str) -> frozenset[int | str]:
    """Return the budget tokens one table cell states, read the way a call site's budget is read.

    Seconds are taken from the prose, because a table writes them as a count rather than as code,
    and a quoted token contributes the last name of its field path - or its number, when a table
    quotes one.
    """
    quoted = BACKTICKED.findall(cell)
    tokens: set[int | str] = {int(found) for found in SECONDS.findall(BACKTICKED.sub(" ", cell))}
    for token in quoted:
        last = token.split(".")[-1]
        tokens.add(int(last) if last.isdigit() else last)
    return frozenset(tokens)


@dataclass(frozen=True)
class FieldTable:
    """One field table of a guide: the fields it lists for one receipt, and what it states each holds.

    A table is identified by the schema its own `schema` row states rather than by its position in
    the section, because a section can describe several receipts and a field documented for one of
    them must not satisfy the reading of another.
    """

    schema: str
    stated: dict[str, tuple[str, ...]]

    def fields(self) -> frozenset[str]:
        """Return every field the table lists, including both fields of a row naming two."""
        return frozenset(self.stated)


@dataclass(frozen=True)
class Guide:
    """One guide, read by section so a table elsewhere cannot satisfy a section's contract."""

    path: str

    def text(self) -> str:
        return (ROOT / self.path).read_text()

    def section(self, title: str) -> str:
        """Return the body of one level-two section of the guide."""
        parts = self.text().split(f"\n## {title}\n", 1)
        assert len(parts) == 2, f"{self.path} must keep a '{title}' section"
        return parts[1].split("\n## ", 1)[0]

    def tables(self, title: str) -> list[list[list[str]]]:
        """Return every table of one section as rows of stripped cells, alignment rules removed."""
        found: list[list[list[str]]] = []
        inside = False
        for line in self.section(title).splitlines():
            if not line.startswith("|"):
                inside = False
                continue
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if all(RULE_CELL.match(cell) for cell in cells):
                continue
            if not inside:
                found.append([])
                inside = True
            found[-1].append(cells)
        return found

    def quoted(self, cell: str) -> str:
        """Return the first backticked token of a table cell, which is the value the guide states."""
        match = BACKTICKED.search(cell)
        assert match is not None, f"{self.path}: table cell states no quoted value: {cell!r}"
        return match.group(1)

    def quotes(self, cell: str) -> tuple[str, ...]:
        """Return every backticked token of a table cell, because one row can state several."""
        return tuple(BACKTICKED.findall(cell))

    def prose(self) -> str:
        """Return what the guide says in its own voice: its fenced blocks and its table rows removed.

        A fenced block is a command or a record quoted whole, and every row of a table is already
        answered for by a reading of its own columns, so what is left is the sentences - which no
        reading holds unless one is stated for them.
        """
        body = FENCED.sub("\n", self.text())
        return "\n".join(line for line in body.splitlines() if not line.startswith("|"))

    def field_tables(self, title: str) -> dict[str, FieldTable]:
        """Return the field tables of one section, by the schema each one states in its own rows.

        A field table names the fields of a receipt in its first column and what each one holds in
        its second, and a row may name two fields that only ever appear together. The schema is
        read out of the table instead of being passed in, so a section describing two receipts
        cannot have one table's rows answer for the other.
        """
        found: dict[str, FieldTable] = {}
        for table in self.tables(title):
            header, *body = table
            if header[0] != "Field":
                continue
            stated = {field: self.quotes(row[1]) for row in body for field in self.quotes(row[0])}
            schema = stated.get("schema", ())
            assert len(schema) == 1, (
                f"{self.path}: a field table under '{title}' must state the one schema it describes")
            found[schema[0]] = FieldTable(schema[0], stated)
        assert found, f"{self.path} must keep a field table under '{title}'"
        return found

    def phase_rows(self, title: str) -> dict[str, frozenset[int | str]]:
        """Return the budget each row of the phase table of one section states, by phase label.

        A phase table names in its first column the label a receipt is recorded under and in its
        second where that phase's deadline comes from, which is the pair an operator reads to know
        which budget cut a run short. A label tabulated twice is refused, because one of the two
        rows would answer for the phase and the other could go stale unread.
        """
        found: dict[str, frozenset[int | str]] = {}
        for table in self.tables(title):
            header, *body = table
            if header[0] != "Phase":
                continue
            for row in body:
                label = self.quoted(row[0])
                assert label not in found, (
                    f"{self.path}: '{title}' gives {label} two rows of its own")
                found[label] = stated_budget(row[1])
        assert found, f"{self.path} must keep a phase table under '{title}'"
        return found

    def phase_figures(self, title: str) -> dict[str, frozenset[int]]:
        """Return the figures each row of the phase table of one section states, by phase label.

        A row states a budget in one column and explains in the next how that number is arrived at,
        so the figures of the whole row are read together: which column holds a floor or a ceiling
        is a matter of how the row reads, while every one of them is a number an operator compares
        against the budget a receipt reports. A quoted token that is nothing but digits is read as
        well, so a row quoting its budget rather than writing it out still states it; every other
        quoted token names a field, a path, or a label, whose digits are part of that name.
        """
        found: dict[str, frozenset[int]] = {}
        for table in self.tables(title):
            header, *body = table
            if header[0] != "Phase":
                continue
            for row in body:
                label = self.quoted(row[0])
                assert label not in found, (
                    f"{self.path}: '{title}' gives {label} two rows of its own")
                stated = {int(figure) for cell in row[1:]
                          for figure in FIGURE.findall(BACKTICKED.sub(" ", cell))}
                stated.update(int(token) for cell in row[1:] for token in self.quotes(cell)
                              if token.isdigit())
                found[label] = frozenset(stated)
        assert found, f"{self.path} must keep a phase table under '{title}'"
        return found

    def phase_names(self, title: str) -> frozenset[str]:
        """Return the phase labels the prose of one section names, quoted and called a phase.

        A guide explaining what a receipt holds names phases in sentences as well as in tables - the
        one phase a whole run is wrapped in, the phase a contract field budgets - and such a sentence
        goes stale silently when a label is renamed, because no row states it. What the sentence
        calls a phase is what it is held to, because reading every quoted token of a section as a
        label would hold a field name or a status to the phases a route opens. A section that names
        none is refused rather than read as satisfied, which is what a reading of an empty set would
        be.
        """
        found = frozenset(NAMED_PHASE.findall(self.section(title)))
        assert found, f"{self.path}: '{title}' names no phase for this reading to hold"
        return found

    def phase_nesting(self, title: str) -> dict[str, str | None]:
        """Return the phase each row of the phase table states its own phase is nested in.

        A row states it either as the phase it takes its deadline from or as the phase it is nested
        in, which name the same relation - a phase inherits the deadline of the one it is nested in -
        so both spellings are read, in whichever column the row puts them. A row naming none is read
        as a phase nested in nothing, which is what a cleanup phase is: it carries a budget of its
        own precisely because it takes none from above. Two different phases in one row are refused,
        because an operator reading that row could not tell which deadline bounds the phase.
        """
        found: dict[str, str | None] = {}
        for table in self.tables(title):
            header, *body = table
            if header[0] != "Phase":
                continue
            for row in body:
                label = self.quoted(row[0])
                stated = {name for cell in row[1:] for name in NESTED_IN.findall(cell)}
                assert len(stated) <= 1, (
                    f"{self.path}: '{title}' states two enclosing phases for {label}: {stated}")
                found[label] = stated.pop() if stated else None
        assert found, f"{self.path} must keep a phase table under '{title}'"
        return found

    def failure_rows(self, title: str) -> list[tuple[str, str]]:
        """Return the quoted message and module of every row of one failure table."""
        _, *body = self.tables(title)[0]
        return [(self.quoted(row[0]), self.quoted(row[1])) for row in body]

    def explained_rows(self, title: str) -> list[tuple[str, str, str]]:
        """Return the message, the module, and the explanation of every row of one failure table."""
        header, *body = self.tables(title)[0]
        assert len(header) == 3, (
            f"{self.path}: '{title}' must tabulate a failure, the module behind it, and the fix")
        return [(self.quoted(row[0]), self.quoted(row[1]), row[2]) for row in body]

    def spelled_messages(self, title: str) -> list[tuple[str, str, str]]:
        """Return every message one failure table spells out in full, with the module it names.

        A row quotes only as much of a message as will stay stable and then writes the whole thing
        out in the sentence beside it, which is the spelling an operator matches a log line against.
        A token of that sentence containing the row's own quoted message and longer than it is read
        as that spelling; every other token names a field, a path, or a constant, about which this
        reading says nothing. A section whose rows all quote their message whole has none, so the
        reading is empty rather than refused and a guide is held over its failure tables together.
        """
        return [(message, module, token)
                for message, module, cell in self.explained_rows(title)
                for token in self.quotes(cell) if message in token and token != message]

    def marked_pieces(self, title: str) -> list[tuple[str, str, str]]:
        """Return every piece of a text one failure table marks, with the module it names.

        Where a row explains a failure by a piece of some other text - the prefix the line carries,
        the line an operator greps for - the claim is only that the module still builds that piece,
        so it is read apart from a token spelling a whole message out and held to the literals of
        the module. Marking it in the sentence is what tells such a token from a field or a path
        quoted beside it; a table marking none is read as empty, for the reason above.
        """
        return [(message, module, first or rest)
                for message, module, cell in self.explained_rows(title)
                for first, rest in MARKED_PIECE.findall(cell)]

    def named_artifacts(self, title: str) -> list[tuple[str, str, str]]:
        """Return every file and directory the fixes of one failure table send a reader to.

        A fix is where an operator is told what to open, and the artifacts it quotes are the part
        of that sentence someone has to be able to find: a name no module writes leaves them unable
        to tell a file the run never produced from one they looked for in the wrong place. What
        counts as such a name is decided by `names_artifact`, so the fields, flags and messages
        quoted beside it carry no claim here - each of those has a reading of its own.
        """
        return [(message, module, token)
                for message, module, cell in self.explained_rows(title)
                for token in self.quotes(cell) if names_artifact(token)]

    def named_keys(self, title: str) -> list[tuple[str, str, str]]:
        """Return every bare word the fixes of one failure table name, with the module beside it.

        A fix tells an operator which key to look at - the setting a run was refused over, the key
        of the receipt carrying the verdict, the value a field has to be set to - and a bare word is
        the one quote in that sentence nothing read against the whole repository can hold: a name
        with no path, no case and no extension around it means something only as a word some module
        works in terms of, which is what the column beside it names. What counts as such a word is
        decided by `A_WORD`, so every other quote of the cell is left to the reading that owns it.

        A word quoted this way is not always a key: a fix may explain a failure by the stream a
        program wrote. The two are spelled alike, so which of them a word is cannot be read off the
        cell; a caller holds each word to `word_spellings` or to `commands_run` accordingly.
        """
        return [(message, module, token)
                for message, module, cell in self.explained_rows(title)
                for token in self.quotes(cell) if A_WORD.fullmatch(token)]

    def prose_artifacts(self) -> tuple[str, ...]:
        """Return every file and directory the sentences of the guide send a reader to.

        The whole guide is read rather than one section, because a sentence naming a receipt owes
        the same thing wherever the guide puts it and nothing here can be satisfied by a statement
        made elsewhere. What counts as such a name is decided by `names_run_artifact`, which is
        narrower than the reading of a fix for the reason given there; a name is returned once,
        where the guide first writes it.
        """
        return tuple(dict.fromkeys(token for token in BACKTICKED.findall(self.prose())
                                   if names_run_artifact(token)))
