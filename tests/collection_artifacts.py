"""What one collection step downloads, read out of its own source, by tier and by gate kind.

`InferVerifier._collect_clean_benchmark` is the one place a host-side verifier brings a finished
benchmark home, and the doubles that stand in for a scored run are measured against what it asks
for: `tests/verifier_pod.py` has to publish every artifact such a run records, and
`tests/verifier_artifacts.py` has to write every one into the result directory the reviewing tools
read back. A list written here would let the route grow an artifact without those fixtures growing
with it, so the names are read off the route, under the conditions that select each one:

* a fetch outside every `try` is one the run records - its absence raises, so a fixture that does
  not publish it describes a run that cannot pass. A fetch the step guards with a `try` is
  optional, and its absence is only logged. The optional artifacts travel as a list of names the
  step iterates under that guard, so they are read from the list rather than from its loop;
* a fetch inside a branch on `config.gate_kind` belongs to that kind alone. Nine kinds are scored
  through this one step, four of them collect evidence of their own, and a set measured against
  the plain route alone leaves those artifacts unaccounted for - neither required of a fixture nor
  missed when one stops publishing them;
* a fetch delegated to a helper the step awaits on `self` is followed into that helper, under the
  branch that reached it. The per-case manifest of a video-only run arrives that way, and a
  required fetch moved behind such a helper is what the plain scan used to lose.

Two limits are deliberate, and each is held elsewhere. Only a literal remote path is read, so the
one file per declared case that a media-collecting video run also moves stays outside this scan;
`tests/test_clean_artifact_budget.py` prices that transfer and drives it. And only a branch on the
gate kind is attributed, so a fetch another condition selects is read as belonging to every run of
its tier - the fixed-window evidence of a `bench_serving.window_duration_sec` contract is selected
that way, and is invisible here anyway because it is named from a module constant;
`tests/test_infer_window_config.py` drives it.

This module declares no checks of its own: `tests/test_collection_artifacts.py` holds the scan
against a synthetic collection step, and `tests/test_verifier_pod.py` holds it against a real one.
"""
from __future__ import annotations

import ast
import inspect
import textwrap
from dataclasses import dataclass
from pathlib import PurePosixPath

from verify.inference.infer_verifier import InferVerifier

# The two download contracts the transport offers. A local name bound to either is followed too:
# the video helper resolves the resumable one through `getattr`, falling back to the plain one.
TRANSPORT_METHODS = ('download_file', 'download_completed_file')
# How the collection step spells the field a gate-kind branch compares.
GATE_KIND = 'config.gate_kind'
# The list of artifacts the step collects under a guard, logging each absence.
OPTIONAL_LIST = 'optional_names'
# The collection step itself, the entry point of every scan below.
COLLECTION_STEP = '_collect_clean_benchmark'


@dataclass(frozen=True)
class Fetch:
    """One artifact a collection step asks a pod for, with the tier and branch that select it."""

    name: str
    required: bool
    gate_kind: str | None = None


def gate_kind_selected(test: ast.expr) -> str | None:
    """Return the gate kind an `if` test selects, or None when it tests something else."""
    if (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)
            and ast.unparse(test.left) == GATE_KIND
            and isinstance(test.comparators[0], ast.Constant)
            and isinstance(test.comparators[0].value, str)):
        return test.comparators[0].value
    return None


def download_names(tree: ast.AST) -> set[str]:
    """Name the transport methods and the locals a function binds to one of them.

    A helper that resolves an optional download contract keeps the resolved method in a local, so
    the call that fetches an artifact names neither the environment nor the method. Any local
    assigned from an expression naming a download method is therefore followed as one.
    """
    names = set(TRANSPORT_METHODS)
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)):
            continue
        for value in ast.walk(node.value):
            if ((isinstance(value, ast.Constant) and value.value in TRANSPORT_METHODS)
                    or (isinstance(value, ast.Attribute) and value.attr in TRANSPORT_METHODS)):
                names.add(node.targets[0].id)
    return names


def called_name(call: ast.Call) -> str | None:
    """Return the attribute or local name a call invokes, ignoring how it was reached."""
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return call.func.id if isinstance(call.func, ast.Name) else None


def literal_artifact(call: ast.Call) -> str | None:
    """Return the file name of a call's literal remote path, or None when it is built at runtime."""
    if call.args and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str):
        return PurePosixPath(call.args[0].value).name
    return None


def constant_strings(node: ast.expr | None) -> list[str]:
    """Return the string constants of one expression, in source order, or none if any is dynamic."""
    elements = node.elts if isinstance(node, (ast.List, ast.Tuple)) else [node]
    if any(not (isinstance(element, ast.Constant) and isinstance(element.value, str))
           for element in elements):
        return []
    return [element.value for element in elements]


class Scan:
    """Walk one collection step, following the branch and the tier that select each fetch.

    A method of *owner* is parsed on demand, so a fetch the step delegates to a helper is read
    under the condition that reached the call instead of being lost with it. A helper is followed
    once per branch and tier it is called under: two gate kinds sharing one helper each record what
    it fetches, while a cycle - or a second call site under the same condition, which adds no
    artifact name the first did not - terminates.
    """

    def __init__(self, owner: type, entry: str = COLLECTION_STEP) -> None:
        self.owner = owner
        self.fetches: list[Fetch] = []
        self._walked: set[tuple[str, str | None, bool]] = set()
        self.function(entry)

    def function(self, name: str, kind: str | None = None, guarded: bool = False) -> None:
        """Walk the body of one method, attributing its fetches to *kind* and the *guarded* tier."""
        self._walked.add((name, kind, guarded))
        tree = ast.parse(textwrap.dedent(inspect.getsource(getattr(self.owner, name))))
        self._body(tree.body, download_names(tree), kind, guarded)

    def _body(self, body: list[ast.stmt], downloads: set[str], kind: str | None,
              guarded: bool) -> None:
        for statement in body:
            self._node(statement, downloads, kind, guarded)

    def _node(self, node: ast.AST, downloads: set[str], kind: str | None, guarded: bool) -> None:
        if isinstance(node, ast.Try):
            # Whatever a `try` covers is optional, including its handlers: an absence the step
            # reports instead of raising is one a passing run may leave behind. A `finally` runs
            # either way, so it keeps the tier the statement itself was reached under.
            for optional in (node.body, node.orelse, *[handler.body for handler in node.handlers]):
                self._body(optional, downloads, kind, True)
            self._body(node.finalbody, downloads, kind, guarded)
            return
        if isinstance(node, ast.If):
            # A branch on the gate kind names the only kind that reaches its body; any other test
            # keeps the kind that reached it, which is how a mode checked inside a gate-kind
            # branch stays with that kind. The `else` of a gate-kind test is every other kind, so
            # it is read as belonging to no kind in particular.
            self._body(node.body, downloads, gate_kind_selected(node.test) or kind, guarded)
            self._body(node.orelse, downloads, kind, guarded)
            return
        if isinstance(node, ast.Assign) and self._is_optional_list(node.targets):
            self._optional(constant_strings(node.value), kind)
        if isinstance(node, ast.Call):
            self._call(node, downloads, kind, guarded)
        for child in ast.iter_child_nodes(node):
            self._node(child, downloads, kind, guarded)

    def _call(self, call: ast.Call, downloads: set[str], kind: str | None, guarded: bool) -> None:
        name = called_name(call)
        if name in downloads:
            artifact = literal_artifact(call)
            if artifact is not None:
                self.fetches.append(Fetch(artifact, not guarded, kind))
            return
        if (isinstance(call.func, ast.Attribute) and self._is_optional_list([call.func.value])
                and name in ('append', 'extend')):
            self._optional([element for argument in call.args
                            for element in constant_strings(argument)], kind)
            return
        if (isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)
                and call.func.value.id == 'self' and (name, kind, guarded) not in self._walked
                and inspect.isfunction(getattr(self.owner, str(name), None))):
            self.function(str(name), kind, guarded)

    def _optional(self, names: list[str], kind: str | None) -> None:
        self.fetches.extend(Fetch(PurePosixPath(name).name, False, kind) for name in names)

    @staticmethod
    def _is_optional_list(targets: list[ast.expr]) -> bool:
        return any(isinstance(target, ast.Name) and target.id == OPTIONAL_LIST
                   for target in targets)


def fetches(owner: type = InferVerifier, entry: str = COLLECTION_STEP) -> tuple[Fetch, ...]:
    """Return every artifact the collection step fetches, in source order."""
    return tuple(Scan(owner, entry).fetches)


def gate_kinds(owner: type = InferVerifier, entry: str = COLLECTION_STEP) -> tuple[str, ...]:
    """Name the gate kinds the collection step collects an artifact of its own for."""
    seen = [fetch.gate_kind for fetch in fetches(owner, entry) if fetch.gate_kind is not None]
    return tuple(dict.fromkeys(seen))


def required_artifacts(gate_kind: str | None = None, owner: type = InferVerifier,
                       entry: str = COLLECTION_STEP) -> set[str]:
    """Name the artifacts a scored run of *gate_kind* records, including every run's.

    Called without a gate kind this is the unconditional set: what any passing run publishes,
    whatever it was scored on, and therefore what every result fixture has to carry.
    """
    return {fetch.name for fetch in fetches(owner, entry)
            if fetch.required and fetch.gate_kind in (None, gate_kind)}


def optional_artifacts(gate_kind: str | None = None, owner: type = InferVerifier,
                       entry: str = COLLECTION_STEP) -> list[str]:
    """Name the artifacts a run of *gate_kind* attempts and only logs the absence of, in order."""
    return [fetch.name for fetch in fetches(owner, entry)
            if not fetch.required and fetch.gate_kind in (None, gate_kind)]


def optional_list_is_collected_under_a_guard(owner: type = InferVerifier,
                                             entry: str = COLLECTION_STEP) -> bool:
    """Say whether the step's optional list is iterated with every download inside a `try`.

    The tier of those names is read from the list, not from the loop that fetches them - each
    remote path there is built from the loop variable, which no literal scan can see. This is what
    keeps that reading honest: a list collected outside a guard would hold artifacts whose absence
    voids a run, and calling them optional would shrink what a fixture must publish.
    """
    tree = ast.parse(textwrap.dedent(inspect.getsource(getattr(owner, entry))))
    downloads = download_names(tree)
    for node in ast.walk(tree):
        if not (isinstance(node, ast.For) and isinstance(node.iter, ast.Name)
                and node.iter.id == OPTIONAL_LIST):
            continue
        guarded = {inner for statement in ast.walk(node) if isinstance(statement, ast.Try)
                   for inner in ast.walk(statement)}
        fetched = [inner for inner in ast.walk(node) if isinstance(inner, ast.Call)
                   and called_name(inner) in downloads]
        if fetched and all(inner in guarded for inner in fetched):
            return True
    return False
