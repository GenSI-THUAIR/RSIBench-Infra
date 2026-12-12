"""Read a route guide's failure tables and classify the messages its modules produce.

A guide that quotes a message an operator will read has to be held against the code that produces
it, or the quote outlives every rewording of the message. Both route guides tabulate a failure the
same way - a quoted message, the module behind it, and the fix - and the useful checks are the same
three: the module still produces that text, it produces it the way the table claims, and, where a
table covers a module completely, no rejection the route can reach in that module is missing a row.
Reading a table and classifying a module therefore live here, and each guide applies them to its
own sections.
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

    def quoted_by(self, message: str) -> bool:
        """Say whether one quoted message of a guide names this rejection.

        A message built around a measurement reaches the parser in pieces, so whether a row covers
        a rejection is a question about the whole statement rather than about any one literal.
        """
        return any(message in text for text in self.texts)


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
