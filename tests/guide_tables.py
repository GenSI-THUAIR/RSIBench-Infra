"""Read a route guide's failure tables and classify the messages its modules produce.

A guide that quotes a message an operator will read has to be held against the code that produces
it, or the quote outlives every rewording of the message. Both route guides tabulate a failure the
same way - a quoted message, the module behind it, and the fix - and the useful checks are the same
three: the module still produces that text, it produces it the way the table claims, and, where a
table covers a module completely, no rejection the route can reach in that module is missing a row.
Reading a table and classifying a module therefore live here, and each guide applies them to its
own sections.

Coverage is read by specificity rather than by bare containment, because a row quotes only the
fixed part of a message: a short quote also matches the longer message of a different rejection,
which would let the row covering it stand in for a rejection that has no row of its own. It is
also read per route rather than per module, because a helper both routes share rejects more than
either one can run: the rejections a guide owes rows for are the ones its own verifier reaches.
Specificity decides which row a rejection belongs to, not whether the quote says anything, so the
quote is held against the texts of the whole module as well: a piece several branches build names
the rejection it was credited with only because longer rows claimed the rest.
"""
from __future__ import annotations

import ast
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
BACKTICKED = re.compile(r"`([^`]+)`")
RULE_CELL = re.compile(r"^:?-+:?$")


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
class Handed:
    """The texts one module hands back to a caller, grouped by how each reaches an operator."""

    notes: tuple[str, ...] = ()
    recorded: tuple[str, ...] = ()
    unattributed: tuple[str, ...] = ()


def returned_texts(module: str) -> Handed:
    """Classify the literals one module hands back to a caller instead of raising them.

    A guide tabulates the shapes separately, so they are told apart by what a function promises
    rather than by the shape of one statement. A text is **recorded** when it enters a failure
    list: appended, extended, added with `+=`, handed back inside a list, or handed back by a
    function whose signature promises a container of strings - which also covers a text bound to
    a local first. It reaches the operator through a key of a complete score record. A text is a
    **note** only when the function handing it back promises a string, which a caller interpolates
    into its own raised message, so it still reaches the operator as an exception. Every other text
    a function hands back is **unattributed**: the keys of a returned payload and a module that
    collects its failures in some third shape both land there, and a guide row that quotes one is
    reported as unplaced instead of passing as a note because no other rule claimed it.
    """
    notes: list[str] = []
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
            bucket = (recorded if collected or promises_strings(own)
                      else notes if promises_note(own) else unattributed)
            bucket.extend(string_literals(handed))

    classify(parsed(module), None)
    return Handed(tuple(notes), tuple(recorded), tuple(unattributed))


@dataclass(frozen=True)
class Rejection:
    """One `raise` statement of a module: the exception it builds, and the pieces of its message.

    The exception named is how a module that rejects two different kinds of thing tells them apart:
    the run it was asked to watch, which an operator reads a guide about, and a call its own caller
    got wrong, which no row of a guide can help with. A re-raise of an exception already bound to a
    name builds neither - its text was built where it was constructed - so it names no exception.
    """

    exception: str | None
    texts: tuple[str, ...]

    def matched_texts(self, message: str) -> tuple[str, ...]:
        """Return the texts of this rejection that one quoted message of a guide names.

        A message built around a measurement reaches the parser in pieces, so whether a row covers
        a rejection is a question about the whole statement rather than about any one literal; the
        piece it matched is what says how specifically the row named it.
        """
        return tuple(text for text in self.texts if message in text)

    def quoted_by(self, message: str) -> bool:
        """Say whether one quoted message of a guide names this rejection at all."""
        return bool(self.matched_texts(message))


def rejections_in(node: ast.AST) -> list[Rejection]:
    """Return one record per `raise` statement under one node, in the order the parser reads them."""
    found: list[Rejection] = []
    for child in ast.walk(node):
        if not isinstance(child, ast.Raise):
            continue
        built = stated_name(child.exc.func) if isinstance(child.exc, ast.Call) else None
        found.append(Rejection(built, tuple(string_literals(child))))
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
    branch. A row credited with nothing is one a more specific row already explains, unless it
    quotes a note the module hands back rather than a rejection of its own.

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
    unnamed: tuple[Rejection, ...]
    # Every rejection the reading was measured over, and which row each one was credited to, so a
    # quote can be read back against the texts of the rejections it does not stand for.
    read: tuple[Rejection, ...] = ()
    credited: tuple[tuple[str, Rejection], ...] = ()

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


def coverage(messages: Iterable[str], found: Iterable[Rejection]) -> Coverage:
    """Credit every rejection to the row of one table that names it most specifically.

    A rejection that builds no text of its own is a re-raise of a message built elsewhere, so no
    row can quote it and it is credited to none. A rejection assembled entirely out of joiners has
    no fixed stem a row could quote either, and is reported as named by nobody.

    The attribution is kept alongside the spellings, because a row is read against the rejections
    it was not credited with as well: a quote short enough to be a piece of several of them names
    its own by elimination rather than by the message an operator is holding.
    """
    quoted = list(dict.fromkeys(messages))
    read = list(found)
    named: dict[str, list[str]] = {message: [] for message in quoted}
    unnamed: list[Rejection] = []
    credited: list[tuple[str, Rejection]] = []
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
    """
    notes = returned_texts(module).notes
    return tuple(message for message in found.shadowed()
                 if not any(message in text for text in notes))


def functions(module: str) -> dict[str, ast.AST]:
    """Return the module-level functions of one module, by the name a caller imports them under."""
    return {node.name: node for node in parsed(module).body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}


def reached(module: str, entry_points: Iterable[str]) -> dict[str, ast.AST]:
    """Return the functions of one module that one set of entry points can reach through calls.

    A helper module several routes share rejects more than any one route can run, so a guide held
    against the whole module would promise an operator failures their route cannot produce. What a
    route can produce is what the names it imports reach: those functions, and whatever they call
    inside the same module.
    """
    defined = functions(module)
    found: dict[str, ast.AST] = {}
    pending = [name for name in entry_points if name in defined]
    while pending:
        node = defined[pending.pop()]
        if node.name in found:
            continue
        found[node.name] = node
        for child in ast.walk(node):
            called = stated_name(child.func) if isinstance(child, ast.Call) else None
            if called in defined and called not in found:
                pending.append(called)
    return found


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
class Guide:
    """One route guide, read by section so a table elsewhere cannot satisfy a section's contract."""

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

    def failure_rows(self, title: str) -> list[tuple[str, str]]:
        """Return the quoted message and module of every row of one failure table."""
        _, *body = self.tables(title)[0]
        return [(self.quoted(row[0]), self.quoted(row[1])) for row in body]
