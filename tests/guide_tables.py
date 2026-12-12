"""Read a route guide's failure tables and classify the messages its modules produce.

A guide that quotes a message an operator will read has to be held against the code that produces
it, or the quote outlives every rewording of the message. Both route guides tabulate a failure the
same way - a quoted message, the module behind it, and the fix - and the useful checks are the same
two: the module still produces that text, and it produces it the way the table claims. Reading a
table and classifying a module therefore live here, and each guide applies them to its own sections.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
BACKTICKED = re.compile(r"`([^`]+)`")
RULE_CELL = re.compile(r"^:?-+:?$")


def string_literals(node: ast.AST) -> list[str]:
    """Return every string literal under one node, including the pieces of an f-string."""
    return [child.value for child in ast.walk(node)
            if isinstance(child, ast.Constant) and isinstance(child.value, str)]


def raised_texts(module: str) -> list[str]:
    """Return the literals a `raise` statement of one module builds its message from."""
    tree = ast.parse((ROOT / module).read_text())
    return [text for node in ast.walk(tree)
            if isinstance(node, ast.Raise) for text in string_literals(node)]


def returned_texts(module: str) -> tuple[list[str], list[str]]:
    """Return the literals one module hands back to a caller instead of raising them.

    The two shapes are told apart because a guide tabulates them separately. A bare return is a
    note a caller interpolates into its own raised message, so it still reaches the operator as an
    exception. A literal appended to a failure list, or returned inside one, is a recorded breach:
    it reaches the operator through a key of a complete score record instead.
    """
    tree = ast.parse((ROOT / module).read_text())
    notes: list[str] = []
    recorded: list[str] = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("append", "extend")):
            recorded.extend(string_literals(node))
        elif isinstance(node, ast.Return) and node.value is not None:
            target = recorded if any(isinstance(child, (ast.List, ast.ListComp))
                                     for child in ast.walk(node.value)) else notes
            target.extend(string_literals(node.value))
    return notes, recorded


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
