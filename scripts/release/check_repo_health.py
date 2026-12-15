#!/usr/bin/env python3
"""Offline repository health check for documentation links and public task contracts.

Everything is read from the Git index and the working tree: no cloud credentials, no GPU, no
network access, and no generated artifact is rewritten. The check complements, rather than
replaces, `python -m schemas.build --check tasks/*/` (task compilation) and
`python scripts/release/export_source.py` (credential and private-path scanning).

Check groups:
  links    Every relative markdown link and heading anchor in tracked `*.md` files resolves to a
           tracked file, a tracked directory, or an existing heading in the linked document.
  paths    Every repository path quoted in documentation (runner scripts, configs, evaluators,
           task artifacts) is tracked, either at the repository root or inside `tasks/<task>/`.
  modules  Every module a document names by its file name alone (`run_eval.py`) or relative to the
           directory guide quoting it (`grading/grm_verifier.py`) is still carried by a
           tracked module of this repository. A quote the paths group reads as a repository path
           is left to that group, and an absolute path names a file inside a job rather than a
           module of the checkout, so neither shape is read twice.
  records  Every versioned record or protocol name quoted in documentation (`service-failure/1`,
           the span `rl-curve/4..6`) is still declared by a module of this repository, as the
           `schema` key of a record it builds or as the constant its protocol module binds.
  fields   Every contract field path quoted in documentation (`verifier.timeout_sec`,
           `agentic_rollout.rollout_timeout_sec`) is still read by a module of this repository,
           which reaches the key the path ends in and names every section above it. A field a
           contract records for its reader rather than for a read is answered out of
           RECORDED_FIELDS, whose entries `tests/test_training_contract_reads.py` holds to the
           contracts declaring them and to the modules reading none of them.
  constants Every module constant quoted in documentation (`rl_gate.NON_SCOREABLE_STATUSES`) is
            still bound by a module of this repository named by the quote itself. A bare
            upper-case name is left unread: the guides spell environment variables, receipt
            statuses, and keywords of upstream tools that way, and an assignment is not what
            such a sentence points at.
  callables Every function or method this repository's own modules define is still named by a
            reference the checkout makes - a call, an attribute, or an import - so a helper
            nothing reaches is reported instead of outliving its last caller. A callable handed
            to a framework by a decorator and the vendored modules of UNREACHED_EXEMPTIONS are
            left unread, and an exemption covering no tracked module is reported too.
  tasks    Every `tasks/<task>/task.yaml` keeps the public contract: the required task files, a
           digest-pinned public image, a pinned 40-character model revision, frozen asset
           manifests whose digests match `runtimes/`, public mount prefixes, a positive
           calibrated baseline, and an executable oracle solution. Compiled artifacts are
           generated rather than tracked, so run `python -m schemas.build tasks/*/` first.
  configs  Every Harbor run configuration points at tracked task directories, importable
           environment and verifier modules, and a relative jobs directory.
  workflows Every check the contributor checklist of CONTRIBUTING.md publishes is run by a
            workflow that triggers on a pull request, and every check a workflow runs is published
            by that checklist, so neither side gains a gate the other does not state. The paths a
            workflow runs stay tracked, a grep of a canary document quotes the canary itself, and
            the interpreter a workflow pins stays inside the requires-python range of
            pyproject.toml.
  canary   The contamination canary stays in the documents and in all compiled instructions.
  language Every tracked text file keeps the English-only rule of CONTRIBUTING.md: no CJK or
           fullwidth characters outside the exemptions documented in NON_ENGLISH_EXEMPTIONS or a
           line carrying a `non-english-ok: <reason>` marker. Exemptions that no longer cover any
           file are reported too, so the allowlist shrinks as translations land. Binary files are
           skipped, while a tracked path the working tree cannot read is named here: this is the
           only group that reads every tracked file, whatever else refers to it.

Arguments:
  --only  Run a single check group (links, paths, modules, records, fields, constants, callables,
          tasks, configs, workflows, canary, language); default runs all.

Problems are printed one per line as `<path>[:<line>]: <description>` and the exit code is 1 when
any group reports a problem, so continuous integration and the contributor checklist can gate on it.
A checkout the check cannot read at all — no Git index, an empty index, or an unresolved merge
conflict — is reported as `error: <description>` on stderr with exit code 2 instead, which keeps it
distinct from a readable repository that has problems.
Example: python scripts/release/check_repo_health.py
"""
from __future__ import annotations

import argparse
import ast
from collections.abc import Mapping, Sequence
import fnmatch
import hashlib
import json
from pathlib import Path, PurePosixPath
import posixpath
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harbor_envs.modal.asset_verify import validate_manifest
from schemas.build import StrictYamlError, is_training_scoring, load_yaml_text

CANARY = "9e4c7f1a-3b8d-4e20-9a61-5c0f8d2b4e73"
CANARY_DOCUMENTS = (
    "README.md",
    "PROVENANCE.md",
    "schemas/templates/instruction.md.tmpl",
    "schemas/templates/training-instruction.md.tmpl",
)
PUBLIC_MOUNT_ROOT = "/mnt/rsibench"
PUBLIC_IMAGE = re.compile(r"(?:docker\.io|nvcr\.io|ghcr\.io|quay\.io)/[\w./-]+@sha256:[0-9a-f]{64}$")
REVISION = re.compile(r"[0-9a-f]{40}$")
REPOSITORY = re.compile(r"[\w.-]+/[\w.-]+$")
GENERATED_TASK_FILES = ("task.toml", "instruction.md", "tests/verifier-config.json")
BUILD_HINT = "run 'python -m schemas.build tasks/*/' to compile it"
EXECUTABLE_MODE = 0o100755
EXTERNAL_LINK = ("http://", "https://", "mailto:", "tel:")
LINK = re.compile(r"\]\(\s*([^)\s]*)(?:\s+\"[^\"]*\")?\s*\)")
DOCUMENTED_PATH = re.compile(
    r"(?<![\w./-])((?:assets|configs|datasets|docs|harbor_envs|schemas|scripts|tasks|tests|verify)"
    # Longest extension first, and the match must end the path: '.jsonl' is not a '.json' file, and
    # a compound suffix such as '.json.gz' names neither, so it stays out of this group entirely.
    r"/[\w./-]+\.(?:jsonl|json|py|sh|ya?ml|md|tmpl|toml|cff))(?![\w-]|\.\w)"
)
BACKTICKED = re.compile(r"`([^`\n]+)`")
# A module as prose names one, which is rarely the path the paths group reads: a route guide points
# at `run_eval.py` by file name, and a directory guide at `grading/grm_verifier.py` relative to
# itself, because that is how a reader looking for the module would grep for it. Both spellings are
# relative and end in a module file name, so an absolute path - a file inside a running job, not a
# module of the checkout - is not one of them.
DOCUMENTED_MODULE = re.compile(r"(?:[\w.-]+/)*[A-Za-z_]\w*\.py")
# A versioned record or protocol name as the code spells one: lowercase words joined by dashes, then
# the version the record carries. Every schema this repository stamps into a record, and every curve
# protocol a gate replays, is named this way.
RECORD_NAME = re.compile(r"[a-z][a-z0-9-]*/\d+")
# The same name as a document quotes it, which may be the span a page writes where one protocol has
# several versions: `rl-curve/4..6` states three of them.
DOCUMENTED_RECORD = re.compile(r"([a-z][a-z0-9-]*)/(\d+)(?:\.\.(\d+))?")
# The test suite declares nothing. A fixture goes on asserting a schema long after the code that
# stamped it is gone, which is the rot the records group reports rather than a reason to accept a
# documented name.
NOT_DECLARING = "tests/"
# A contract field path as a document quotes one: the section an operator opens, then the key inside
# it. Every contract of this repository spells a key in lowercase snake_case, and a path has at
# least two segments, because a single name is a constant rather than a path into a contract.
DOCUMENTED_FIELD = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+")
# A trailing extension makes a quoted token a file rather than a field. Kept beside the field
# reading rather than shared with DOCUMENTED_PATH: that group reads a path by its directory, so it
# needs the extensions a tracked file carries, while this one needs the extensions that disqualify
# a dotted name, including those of the run artifacts the guides name.
FIELD_EXTENSIONS = frozenset({"cff", "gz", "json", "jsonl", "log", "md", "mp4", "pid", "py", "rc",
                              "sh", "tmpl", "toml", "txt", "yaml", "yml"})
# The calls a module reads a key through instead of subscripting it.
KEY_CALLS = frozenset({"get", "pop", "setdefault"})
# The helper a trusted driver reads a required field through, naming the block it is missing from:
# `declared(dataset, "renderer", where)` is the read `dataset["renderer"]` would be, refused with the
# block in the message rather than as a bare key error. The key is the second argument, the way the
# key a KEY_CALLS call reads is its first, and the helper is called by its own name, so the branch
# below looks for a plain name in the `func` position rather than an attribute.
FIELD_CALLS = frozenset({"declared"})
# A key a module spells into a record it writes as text: the shell probe of harbor_envs/agents.py
# prints its JSON record from a format string, so `sha256` is a key of that record and appears in no
# Python mapping.
SPELLED_KEY = re.compile(r'"([a-z][a-z0-9_]*)"\s*:')
# A module constant as the code binds one: upper-case words joined by underscores, assigned at the
# top level of a module.
CONSTANT_NAME = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*")
# The same constant as a document quotes it, qualified by the module binding it:
# `rl_gate.NON_SCOREABLE_STATUSES`. Both halves are required, because the name alone has no answer -
# a constant only means something as the assignment one module makes - and because the guides spell
# environment variables (`RSIBENCH_SMOKE`), receipt statuses (`TIMED_OUT`), and keywords of upstream
# tools (`FROM`, `EPIPE`) as bare upper-case tokens, which belong to no assignment at all or - for
# the few words a module happens to reuse - to one the sentence has nothing to do with. The module
# half is lower-case, as every module of this repository is named, so `FP8.E4M3` stays a value rather
# than a constant of a module called `FP8`.
DOCUMENTED_CONSTANT = re.compile(r"([a-z_][a-z0-9_]*)\.([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*)")
# The trees whose modules this repository writes itself, which is where a helper nobody calls is
# rot rather than an interface. A task environment tree is left out: those modules patch an upstream
# framework and vendor model code, so the caller of a method defined there is the framework, outside
# this checkout entirely. The test suite is left out as a definer for the same reason in reverse -
# pytest calls a test by collecting it, so nothing in the checkout names one - while a call a test
# makes still answers, the suite being how most of these modules are driven at all.
OWN_MODULE_TREES = ("harbor_envs/", "schemas/", "scripts/", "verify/")
# A decorator that hands a callable to whatever calls it: pydantic calls a validator or a serializer
# of a model by no name this reading can see. Narrow on purpose - `property`, `staticmethod`,
# `classmethod`, `override`, and `contextmanager` leave the name callers still use, so a dead one
# among those is reported rather than exempt.
REGISTERING_DECORATORS = frozenset({"field_validator", "model_serializer", "model_validator"})
# Fields a published contract declares for whoever reads it rather than for a read, mapped to what
# each is there for, spelled the way a guide quotes one: the section inside `verifier.scoring` and
# the key, or the block alone where a whole block is recorded. A contract is the document a third
# party edits, so a key that changes nothing has to be documented as such rather than left looking
# like a knob - which is what these entries let a guide do without the group below reporting the
# sentence. An entry no published contract declares any more, one the training guide explains
# nowhere, or a recorded key some module has started reading is reported by
# `tests/test_training_contract_reads.py`, which walks the contracts this table answers for: the
# table shrinks as a field is retired or wired up. Those directions belong to the walk rather than
# to this module because a table naming a field spells it, so the reading below answers for every
# entry held here. A recorded block is held to the first two directions only, for the reason the
# group below documents: every key inside `recipe` is answered by whichever module spells that word
# beside a key of its own.
RECORDED_FIELDS = {
    "checkpoints_base": "the directory a run keeps checkpoints under, handed to the training job as"
                        " HARBOR_CHECKPOINTS_BASE by whichever branch declares one",
    "record_durable_root": "where an operator recording curve assets keeps them; the hand-run"
                           " recorder takes that directory as an argument instead",
    "recipe": "the upstream recipe, revisions, and image state a task was built from, recorded for"
              " whoever reproduces the baseline",
    "readiness.note": "prose on why the readiness endpoint answers when it does, for the author of"
                      " a cluster provider",
    "dataset.subset": "the upstream dataset configuration a staged file came from, which the digests"
                      " beside it pin",
    "dataset.epoch_count": "how many epochs the staged dataset covers, which the step counts of the"
                           " workload size instead",
    "dataset.parquet_sha256": "the digest of the Parquet twin of a prompt file; a run reads the"
                              " JSONL and is held to jsonl_sha256",
    "gate_policy.retry_on_inconclusive": "recorded as zero because no route retries an inconclusive"
                                         " verdict; a non-zero value would describe behaviour no"
                                         " module has",
    "gate_policy.calibration_source": "how the admitted thresholds were calibrated, argued in prose"
                                      " for a reviewer rather than read by the gate",
    "performance_baseline.extra": "the measurement detail a recorded baseline keeps beside the"
                                  " timing its schema reads, for whoever compares a run against it",
}
# Modules whose callables answer to an upstream caller rather than to this checkout, mapped to the
# reason, the way NON_ENGLISH_EXEMPTIONS maps a glob. An exemption covering no tracked module is
# reported, so the list shrinks when a vendored file goes.
UNREACHED_EXEMPTIONS = {
    "verify/inference/vendored_bench_serving.py": "vendored sglang bench_serving, entered by its own"
                                                  " command line",
}
TASK_YAML = re.compile(r"tasks/([^/]+)/task\.yaml$")
RUN_CONFIG = re.compile(r"configs/harbor-[\w.-]+\.ya?ml$")
WORKFLOW = re.compile(r"\.github/workflows/[\w.-]+\.ya?ml$")
WORKFLOW_ROOT = ".github/workflows/"
# The checklist a contributor is told to run before opening a pull request, and the heading its
# block sits under. One document publishes it, so the gate has one thing to agree with.
CHECKLIST_DOCUMENT = "CONTRIBUTING.md"
CHECKLIST_HEADING = "## Local Validation Checklist"
# A command that exercises this repository rather than the environment around it: a module entry
# point or a tracked script. Environment setup - installing the lockfile, activating the virtual
# environment - is left unread, because a gate does it differently from a workstation and nothing
# about the repository rots when it does.
REPOSITORY_COMMAND = re.compile(r"python\s+(?:-m\s+[\w.]+|[\w./-]+\.py)(?:\s+[^\s|&;#]+)*")
# The runner a workflow step wraps the same command in, which a workstation inside the virtual
# environment does not need. Stripping it is what lets the two sides be compared as written.
RUNNER_PREFIX = "uv run "
# A grep of one document for one quoted literal, which is how a workflow asserts the canary.
CANARY_GREP = re.compile(r"grep\s+-\w+\s+'([^']*)'\s+([\w./-]+)")
# The interpreter a workflow pins and the range the project metadata accepts.
PYTHON_VERSION_KEY = "python-version"
PROJECT_METADATA = "pyproject.toml"
REQUIRES_PYTHON = re.compile(r'^requires-python\s*=\s*"([^"]+)"', re.MULTILINE)
# Only the two bounds a numeric range is written with are read; any other specifier leaves the
# comparison unmade rather than guessed at.
VERSION_BOUND = re.compile(r"(>=|<)\s*(\d+(?:\.\d+)*)")
# CJK punctuation, ideographs, compatibility ideographs, and fullwidth forms. Latin-1 punctuation
# such as an em dash stays allowed, so prose and author names in the documents are untouched.
NON_ENGLISH = re.compile("[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]")
NON_ENGLISH_ESCAPE = "non-english-ok:"
NON_ENGLISH_EXEMPTIONS = {
    "tasks/*/environment/launch.sh": "byte-frozen baseline protocol (assets/lite-protocol-sha256.json)",
    "tasks/*/solution/solve.sh": "byte-frozen delivery protocol (assets/lite-protocol-sha256.json)",
    "tasks/*/runtimes/*.json": "recorded calibration evidence with frozen digests",
    "tasks/*/runtimes/baseline-history/*.json": "recorded calibration evidence with frozen digests",
    "tasks/infer-museglimmer-30b/task.yaml": "published task statement compiled into instruction.md",
    "tasks/train-*/environment/*.py": "byte-frozen evaluation_baseline asset verified by task.yaml SHA-256",
    "tasks/train-*/environment/prepare_recipe.sh": "byte-frozen evaluation_baseline asset verified by task.yaml SHA-256",
    "tasks/train-*/environment/recipe_extensions/*": "byte-frozen evaluation_baseline asset verified by task.yaml SHA-256",
}


def anchor_slug(title: str) -> str:
    """Return the GitHub heading anchor of one markdown heading title."""
    text = re.sub(r"<[^>]+>", "", title)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    return re.sub(r"[^\w\- ]", "", text.replace("`", "").lower()).replace(" ", "-")


def heading_anchors(text: str) -> set[str]:
    """Return every anchor a markdown document exposes, ignoring fenced code blocks."""
    anchors: set[str] = set()
    repeats: dict[str, int] = {}
    fenced = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
            continue
        if fenced:
            continue
        heading = re.match(r"(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if heading:
            slug = anchor_slug(heading.group(2))
            seen = repeats.get(slug, 0)
            repeats[slug] = seen + 1
            anchors.add(slug if not seen else f"{slug}-{seen}")
        anchors.update(match.group(1) for match in re.finditer(r"<a\s+(?:name|id)=\"([^\"]+)\"", line))
    return anchors


def markdown_link_targets(text: str) -> list[str]:
    """Return every markdown link target of a document, in document order."""
    return [match.group(1) for match in LINK.finditer(text)]


def relative_link_targets(text: str) -> list[str]:
    """Return repository-relative markdown link targets without anchors, skipping pure anchors."""
    targets = []
    for target in markdown_link_targets(text):
        if target.startswith(EXTERNAL_LINK) or target.startswith("#"):
            continue
        path = target.split("#", 1)[0]
        if path:
            targets.append(path)
    return targets


def resolve_link(name: str, target: str) -> str | None:
    """Resolve a link target against the document holding it; None when it escapes the repository."""
    if target.startswith("/"):
        joined = posixpath.normpath(target.lstrip("/"))
    else:
        joined = posixpath.normpath(posixpath.join(posixpath.dirname(name), target))
    return None if joined == ".." or joined.startswith("../") else joined


def field(config: dict, dotted: str, default=None):
    """Return a nested mapping value addressed by a dotted path, or default when absent."""
    value = config
    for key in dotted.split("."):
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def mapping_node(value, name: str, label: str) -> tuple[dict, list[str]]:
    """Return a contract node that must be a mapping, or the problem naming the shape it has.

    An absent node reads as an empty mapping so the checks that follow report their own missing
    fields; a node of another shape is named once instead of raising from the first `.get` call.
    """
    if value is None:
        return {}, []
    if isinstance(value, dict):
        return value, []
    return {}, [f"{name}: {label} must be a mapping, not {type(value).__name__}"]


def sequence_node(value, name: str, label: str) -> tuple[list, list[str]]:
    """Return a contract node that must be a list, or the problem naming the shape it has.

    Without this a quoted scalar is iterated character by character, which reports one problem per
    character of the value rather than the one problem the contract actually has.
    """
    if value is None:
        return [], []
    if isinstance(value, list):
        return value, []
    return [], [f"{name}: {label} must be a list, not {type(value).__name__}"]


def read_tracked_bytes(repo: "Repo", name: str, label: str) -> tuple[bytes, list[str]]:
    """Return the bytes of one file, or the problem explaining why the working tree does not read it.

    Index membership does not imply a readable file: a path deleted with `rm` instead of `git rm` is
    named as a problem so one such file neither raises out of the run nor hides the problems of
    every file checked after it.
    """
    try:
        return repo.read_bytes(name), []
    except OSError as exc:
        return b"", [f"{name}: {label} is unreadable in the working tree: {exc.strerror or exc}"]


def read_tracked_text(repo: "Repo", name: str, label: str) -> tuple[str, list[str]]:
    """Return the text of one file, or the problem explaining why it does not read as UTF-8 text."""
    raw, unreadable = read_tracked_bytes(repo, name, label)
    if unreadable:
        return "", unreadable
    try:
        # Spelled out for the same reason Repo.read_text names the encoding: the verdict on a
        # tracked file must read the same way on every operator's machine.
        return raw.decode("utf-8"), []
    except UnicodeDecodeError as exc:
        return "", [f"{name}: {label} is not valid UTF-8 text: {exc.reason}"]


def read_yaml(repo: "Repo", name: str, label: str) -> tuple[dict, list[str]]:
    """Return the mapping of one tracked YAML file, or the problem naming why it does not load.

    The three causes stay apart because they need three different fixes: a file deleted with `rm`
    instead of `git rm`, one saved in another encoding, and one whose YAML is malformed. The first
    two are worded the way every other group words them, and the malformed one carries the cause
    the strict loader names, which is where its line number lives.
    """
    text, unreadable = read_tracked_text(repo, name, label)
    if unreadable:
        return {}, unreadable
    try:
        return load_yaml_text(text, name), []
    except StrictYamlError as exc:
        # The loader names the source it was handed, which is this file; the problem line already
        # starts with that path, so the cause is reported without repeating it.
        cause = str(exc).removeprefix(f"{name}: ")
        return {}, [f"{name}: {label} does not load as a strict YAML mapping: {cause}"]


def read_json(repo: "Repo", name: str, label: str) -> tuple[dict, list[str]]:
    """Return the mapping of one tracked JSON file, or the problem explaining why it does not load."""
    try:
        document = json.loads(repo.read_bytes(name))
    except OSError:
        return {}, [f"{name}: {label} is tracked but unreadable in the working tree"]
    except ValueError as exc:
        return {}, [f"{name}: {label} is not valid JSON: {exc}"]
    if not isinstance(document, dict):
        return {}, [f"{name}: {label} must contain a JSON object"]
    return document, []


class Repo:
    """Read-only view of the Git-tracked files of a checkout, with their index file modes."""

    def __init__(self, root: Path, tracked: dict[str, int]):
        self.root = Path(root)
        self.tracked = dict(tracked)
        self.directories = {str(parent) for name in self.tracked
                            for parent in PurePosixPath(name).parents} - {"."}

    @classmethod
    def from_git(cls, root: Path = ROOT) -> "Repo":
        """Read the index of a checkout, refusing a tree whose index cannot be judged as published."""
        listing = subprocess.run(["git", "ls-files", "--stage", "-z"], cwd=root,
                                 capture_output=True, text=True)
        if listing.returncode != 0:
            detail = listing.stderr.strip().splitlines()[-1:] or [f"git exited with {listing.returncode}"]
            raise ValueError(f"not a Git checkout; the health check reads the index ({detail[0]})")
        tracked = {}
        for entry in listing.stdout.split("\0"):
            if entry:
                meta, _, name = entry.partition("\t")
                mode, _, stage = meta.split()
                if stage != "0":
                    # A conflicted path carries up to three stages whose modes and contents differ,
                    # so no single answer about the published file exists until the merge resolves.
                    raise ValueError(f"{name}: unmerged index entry; resolve the merge before checking")
                tracked[name] = int(mode, 8)
        if not tracked:
            raise ValueError("No Git-tracked files found; run the health check inside a checkout")
        return cls(root, tracked)

    def has_file(self, name: str) -> bool:
        return name in self.tracked

    def has_directory(self, name: str) -> bool:
        return name in self.directories

    def has_generated(self, name: str) -> bool:
        """Return whether a compiled artifact, which stays untracked by design, exists on disk."""
        return (self.root / name).is_file()

    def mode(self, name: str) -> int | None:
        return self.tracked.get(name)

    def read_text(self, name: str) -> str:
        # Tracked text is UTF-8 by contract, so decoding never depends on the operator's locale.
        return (self.root / name).read_text(encoding="utf-8")

    def read_bytes(self, name: str) -> bytes:
        return (self.root / name).read_bytes()

    def markdown_files(self) -> list[str]:
        return [name for name in sorted(self.tracked) if name.endswith(".md")]

    def task_ids(self) -> list[str]:
        return sorted(match.group(1) for name in self.tracked if (match := TASK_YAML.fullmatch(name)))

    def run_configs(self) -> list[str]:
        return sorted(name for name in self.tracked if RUN_CONFIG.fullmatch(name))

    def workflows(self) -> list[str]:
        return sorted(name for name in self.tracked if WORKFLOW.fullmatch(name))


def check_links(repo: Repo) -> list[str]:
    """Report relative markdown links that point at untracked paths or missing headings."""
    problems = []
    anchors: dict[str, set[str] | None] = {}
    for name in repo.markdown_files():
        text, unreadable = read_tracked_text(repo, name, "tracked document")
        if unreadable:
            problems.extend(unreadable)
            continue
        for match in LINK.finditer(text):
            target = match.group(1)
            if target.startswith(EXTERNAL_LINK):
                continue
            line = text.count("\n", 0, match.start()) + 1
            where = f"{name}:{line}"
            path, _, anchor = target.partition("#")
            if not path and not anchor:
                problems.append(f"{where}: empty link target")
                continue
            resolved = name if not path else resolve_link(name, path)
            if resolved is None:
                problems.append(f"{where}: link escapes the repository: {target}")
            elif repo.has_file(resolved):
                if anchor and resolved.endswith(".md"):
                    if resolved not in anchors:
                        # A linked document that does not read is a tracked document too, so the
                        # loop above reports it; its anchors stay unjudged rather than all missing.
                        linked, unreadable = read_tracked_text(repo, resolved, "linked document")
                        anchors[resolved] = None if unreadable else heading_anchors(linked)
                    known = anchors[resolved]
                    if known is not None and anchor not in known:
                        problems.append(f"{where}: link anchor has no matching heading: {target}")
            elif not repo.has_directory(resolved):
                problems.append(f"{where}: link target is not tracked by Git: {target}")
    return problems


def documented_path_exists(repo: Repo, candidate: str, task_ids: list[str]) -> bool:
    """Return whether a documented path names a tracked path or a compiled per-task artifact."""
    if repo.has_file(candidate) or repo.has_directory(candidate):
        return True
    if candidate.endswith(GENERATED_TASK_FILES):
        # Compiled artifacts stay untracked; the tasks group verifies that every task carries them.
        return candidate in GENERATED_TASK_FILES or repo.has_generated(candidate)
    # Documentation also quotes paths relative to a task directory rather than to the root.
    return any(repo.has_file(f"tasks/{task_id}/{candidate}") for task_id in task_ids)


def check_documented_paths(repo: Repo) -> list[str]:
    """Report repository paths quoted in documentation that no longer exist."""
    problems = []
    task_ids = repo.task_ids()
    for name in repo.markdown_files():
        text, unreadable = read_tracked_text(repo, name, "tracked document")
        if unreadable:
            problems.extend(unreadable)
            continue
        for match in DOCUMENTED_PATH.finditer(text):
            candidate = match.group(1)
            if not documented_path_exists(repo, candidate, task_ids):
                line = text.count("\n", 0, match.start()) + 1
                problems.append(f"{name}:{line}: documented path is not tracked by Git: {candidate}")
    return problems


def documented_modules(token: str) -> tuple[str, ...]:
    """Return the module spelling one quoted token states, or none when it states none.

    The whole token has to be the spelling, the way `documented_constants` requires the whole token:
    a command quoting a script, or a sentence with a module in the middle of it, carries a path the
    paths group already reads character by character, and reading it here as well would report one
    stale quote twice. A token that group reads as a repository path is left to it for the same
    reason, which leaves this group the two shortened spellings prose actually uses.
    """
    if DOCUMENTED_MODULE.fullmatch(token) is None or DOCUMENTED_PATH.fullmatch(token) is not None:
        return ()
    return (token,)


def tracked_module_suffixes(repo: Repo) -> set[str]:
    """Return every spelling a document can name a tracked module by: each suffix of its path.

    A module is answered by the path it sits at and by every tail of that path, because a quote
    shortens the path from the left - the file name alone, or as much of the tree as the page
    needs. Several modules may share a tail, a per-task `build.py` beside another, and all of them
    answer for it, the way a reader grepping for the name would find them all.
    """
    suffixes = set()
    for name in repo.tracked:
        if not name.endswith(".py"):
            continue
        segments = name.split("/")
        suffixes.update("/".join(segments[index:]) for index in range(len(segments)))
    return suffixes


def check_documented_modules(repo: Repo) -> list[str]:
    """Report modules quoted in documentation that this checkout no longer carries.

    A guide names a module where the reader's next step is to open it, and prose names it the way a
    reader would grep for it rather than by its full path: `run_eval.py` in the standalone guide,
    `grading/grm_verifier.py` in the directory guide of the tree above it. Neither spelling is a
    path the `paths` group can resolve - one has no directory at all, the other is relative to the
    page quoting it - so until this group existed, renaming or deleting a module left every such
    sentence pointing at a file nobody can open, with every other group still green.

    What the group answers is only that some tracked module carries the quoted spelling. A module
    moved to another tree keeps answering for its file name, which is deliberate: that spelling is
    what the sentence states, and a reader grepping for it still lands on the module. What it
    reports is the rot the spelling cannot survive - the module renamed, retired, or never tracked
    at all - which is the state in which the sentence sends the reader nowhere.
    """
    carried = tracked_module_suffixes(repo)
    problems = []
    for name in repo.markdown_files():
        text, unreadable = read_tracked_text(repo, name, "tracked document")
        if unreadable:
            problems.extend(unreadable)
            continue
        for match in BACKTICKED.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            for module in documented_modules(match.group(1)):
                if module not in carried:
                    problems.append(f"{name}:{line}: documented module name matches no tracked"
                                    f" module: {module}")
    return problems


def documented_records(token: str) -> tuple[str, ...]:
    """Return the record names one quoted token of a document states, or none when it states none.

    The whole token has to be the name. A page also quotes a sample line that begins with one - a
    gate verdict read back out of a result file - and the record that line came from is already
    named where the page introduces it, so reading a name out of the middle of a quoted line would
    add nothing and would report whatever else such a line happens to contain.

    A span is read version by version, in the order the versions run, so a page still listing a
    retired version of a protocol is reported for that version alone and keeps the ones it has.
    """
    match = DOCUMENTED_RECORD.fullmatch(token)
    if match is None:
        return ()
    name, first, last = match.group(1), int(match.group(2)), match.group(3)
    if last is None:
        return (f"{name}/{first}",)
    low, high = sorted((first, int(last)))
    return tuple(f"{name}/{version}" for version in range(low, high + 1))


def declared_records(repo: Repo) -> tuple[set[str], list[str]]:
    """Return every record name this repository's code declares, with the modules it cannot read.

    A name is declared in one of two places: the `schema` key of a mapping a module builds, which is
    the record as it reaches a trial, or a module-level constant of the module implementing a
    protocol, which is what its driver stamps an identity from. A module that only compares a value
    against a name is a reader of that protocol rather than its author, so what retires a name is
    deleting the declaration - and accepting every literal instead would keep a retired protocol
    documented for as long as one caller still listed it. The test suite declares nothing, for the
    reason given at `NOT_DECLARING`.
    """
    declared: set[str] = set()
    problems: list[str] = []
    for name in sorted(repo.tracked):
        if not name.endswith(".py") or name.startswith(NOT_DECLARING):
            continue
        text, unreadable = read_tracked_text(repo, name, "tracked module")
        if unreadable:
            problems.extend(unreadable)
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError as exc:
            problems.append(f"{name}:{exc.lineno or 0}: module does not parse, so the records it"
                            f" declares cannot be read: {exc.msg}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                declared.update(
                    value.value for key, value in zip(node.keys, node.values)
                    if isinstance(key, ast.Constant) and key.value == "schema"
                    and isinstance(value, ast.Constant) and isinstance(value.value, str)
                    and RECORD_NAME.fullmatch(value.value))
        declared.update(
            node.value.value for node in tree.body
            if isinstance(node, (ast.Assign, ast.AnnAssign))
            and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
            and RECORD_NAME.fullmatch(node.value.value))
    return declared, problems


def check_documented_records(repo: Repo) -> list[str]:
    """Report versioned record and protocol names quoted in documentation that no module declares.

    A guide names the record an operator is to open and the protocol a gate replays beside the
    repository paths the `paths` group holds, and such a name rots the same way a renamed file does.
    The difference is that nothing in the checkout is called `service-failure/1`, so neither the
    link check nor the path check can see it: a bumped schema version leaves every sentence quoting
    the old one describing a record no trial has carried since. Reading those names against the
    declarations themselves is what turns that into a reported problem.
    """
    declared, problems = declared_records(repo)
    for name in repo.markdown_files():
        text, unreadable = read_tracked_text(repo, name, "tracked document")
        if unreadable:
            problems.extend(unreadable)
            continue
        for match in BACKTICKED.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            problems.extend(
                f"{name}:{line}: documented record schema is declared by no module: {record}"
                for record in documented_records(match.group(1)) if record not in declared)
    return problems


def constant_spellings(tree: ast.Module) -> dict[str, set[str]]:
    """Return the string each top-level constant of a module is bound to, by the name it binds it to.

    A module that names a contract block through a constant - `config[POLICY_BLOCK]`, the way the
    curve protocols name the block every refusal raised under it is built from - reaches the key
    that constant spells, and nothing is reached under the name `POLICY_BLOCK`, which is no key a
    contract declares. So the reading below resolves a name standing in a key position through this
    mapping. The value is a set because the mappings of several modules are merged into one: a
    constant name two modules bind answers for both spellings, which is the same direction the rest
    of this reading takes, to answer rather than to report.
    """
    spelled: dict[str, set[str]] = {}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)):
            for target in node.targets:
                if isinstance(target, ast.Name) and CONSTANT_NAME.fullmatch(target.id):
                    spelled.setdefault(target.id, set()).add(node.value.value)
    return spelled


def named_key(node: ast.expr, spelled: Mapping[str, set[str]]) -> set[str]:
    """Return the keys one expression standing in a key position names.

    A string literal names itself. A name or an attribute names whatever constant spellings answer
    for it, which is how a block reached through a constant is read as the block rather than as the
    constant: an attribute is taken by its last segment, so `base.POLICY_BLOCK` resolves through the
    same mapping as the bare name the module importing it spells. Anything else - a loop variable, a
    parameter, an expression - names nothing, because what it stands for is not readable here.
    """
    if isinstance(node, ast.Constant):
        return {node.value} if isinstance(node.value, str) else set()
    name = getattr(node, "id", None) or getattr(node, "attr", None)
    return set(spelled.get(name, ()))


def module_field_names(tree: ast.Module,
                       spelled: Mapping[str, set[str]] | None = None) -> tuple[set[str], set[str], set[str]]:
    """Return the keys a module handles, the names it binds, and the module heads it imports.

    A key is a name the module reaches a value by: a mapping subscript, an attribute it reads, the
    first argument of `get`/`pop`/`setdefault`, the field argument of a `FIELD_CALLS` helper - which
    is how a trusted driver reads a required field and names the block declaring none - a key of a
    mapping it builds, a member of a literal collection - which is how a validator enumerates the
    keys a section accepts - or a key it spells into a record it writes as text rather than as a
    mapping. A field a typed model declares as a class-level annotation is a key too: a block handed
    to `model_validate` is reached field by field by those annotations and by no subscript, so
    reading the annotation is the only way `Calibration.method` answers for the key the contract
    declares. A bound name is a name the module
    assigns or takes as a parameter, which is how a section reaches the function that validates it:
    `sft_performance_contract.py` is handed the `summary` block and reads `warmup_step_count` out of
    it, and the section name appears nowhere else in the module.

    An attribute in the `func` position of a call is the method a module calls, not a key it reaches,
    so `failures.append(...)` answers for no field named `append`. Dropping those names is what keeps
    the reading from answering for a path whose leaf is a method of anything; the key a
    `get`/`pop`/`setdefault` call reads is its first argument, which the call branch below takes, so
    the narrowing leaves that branch whole.

    Each of those three key positions is read through `named_key`, so a key the module names through
    a constant is the key that constant spells. The spellings default to the ones this module binds
    itself; a caller reading a whole checkout passes the merged mapping instead, which is what lets
    a module answer for a block it was handed the name of by the module that binds it.
    """
    spelled = constant_spellings(tree) if spelled is None else spelled
    called = {node.func for node in ast.walk(tree)
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
    keys: set[str] = {statement.target.id
                      for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
                      for statement in node.body
                      if isinstance(statement, ast.AnnAssign)
                      and isinstance(statement.target, ast.Name)}
    bound: set[str] = set()
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript):
            keys |= named_key(node.slice, spelled)
        elif isinstance(node, ast.Attribute):
            if node not in called:
                keys.add(node.attr)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr in KEY_CALLS and node.args:
                keys |= named_key(node.args[0], spelled)
            elif (isinstance(node.func, ast.Name) and node.func.id in FIELD_CALLS
                    and len(node.args) > 1):
                keys |= named_key(node.args[1], spelled)
        elif isinstance(node, ast.Dict):
            keys.update(key.value for key in node.keys
                        if isinstance(key, ast.Constant) and isinstance(key.value, str))
        elif isinstance(node, (ast.Set, ast.List, ast.Tuple)):
            keys.update(element.value for element in node.elts
                        if isinstance(element, ast.Constant) and isinstance(element.value, str))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            keys.update(SPELLED_KEY.findall(node.value))
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.Import):
            imported.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            imported.add(node.module.split(".")[0])
    return keys, bound, imported


def field_readers(repo: Repo,
                  skip: Sequence[str] = ()) -> tuple[list[tuple[set[str], set[str]]], set[str], list[str]]:
    """Return what each module reads, the module heads the code imports, and unreadable modules.

    The test suite answers nothing, for the reason given at `NOT_DECLARING`: a fixture goes on
    spelling a field long after the contract stopped carrying it. A caller may name further modules
    to skip, which is how the walk over a published contract leaves out the module carrying the
    ledger of fields that walk cannot answer for. The imported heads are collected here because the
    same parse already has them, and because they are what tells a contract field apart from a
    dotted Python name - `sys.executable` and `schemas.build` are answered by the import graph
    rather than by any contract.

    Every module is parsed before any is read, because the constant spellings of all of them answer
    for a key named through a constant: the module that binds the name and the modules handed it are
    rarely the same one, and neither a subscript nor an import tells a reader what the name spells.
    """
    trees: list[ast.Module] = []
    problems: list[str] = []
    for name in sorted(repo.tracked):
        if not name.endswith(".py") or name.startswith(NOT_DECLARING) or name in skip:
            continue
        text, unreadable = read_tracked_text(repo, name, "tracked module")
        if unreadable:
            problems.extend(unreadable)
            continue
        try:
            trees.append(ast.parse(text))
        except SyntaxError as exc:
            problems.append(f"{name}:{exc.lineno or 0}: module does not parse, so the contract"
                            f" fields it reads cannot be read: {exc.msg}")
            continue
    spelled: dict[str, set[str]] = {}
    for tree in trees:
        for constant, values in constant_spellings(tree).items():
            spelled.setdefault(constant, set()).update(values)
    readers: list[tuple[set[str], set[str]]] = []
    imported: set[str] = set()
    for tree in trees:
        keys, bound, heads = module_field_names(tree, spelled)
        readers.append((keys, bound))
        imported |= heads
    return readers, imported, problems


def documented_fields(token: str, imported: set[str]) -> tuple[str, ...]:
    """Return the field path one quoted token of a document states, or none when it states none.

    The whole token has to be the path, and it has to name a key inside a section: a single name is
    a constant rather than a path into a contract, and belongs to whichever module binds it. A
    trailing file extension makes the token a repository path, which the `paths` group holds, and a
    leading module the code imports makes it a Python name, which the import itself holds.
    """
    if DOCUMENTED_FIELD.fullmatch(token) is None:
        return ()
    segments = token.split(".")
    if segments[-1] in FIELD_EXTENSIONS or segments[0] in imported:
        return ()
    return (token,)


def field_read(path: str, keys: set[str], bound: set[str]) -> bool:
    """Return whether one module reaches the field a path addresses."""
    *sections, leaf = path.split(".")
    return leaf in keys and all(section in keys or section in bound for section in sections)


def check_documented_fields(repo: Repo, recorded: dict[str, str] | None = None) -> list[str]:
    """Report contract field paths quoted in documentation that no module of this repository reads.

    A guide tells an operator which field of `task.yaml` or of a run configuration decides a budget,
    a gate, or a staged asset, and a renamed or retired field leaves every such sentence describing
    a key nothing parses any more. No file in the checkout is called `agentic_rollout`, and a field
    an optional section declares appears in no shipped contract at all, so neither the path check nor
    the task contract check can see it: the answer is held by the module that reads the section.

    A path is answered when one module reaches its last segment as a key and names every section
    above it, which binds the sentence to `rollout_timeout_sec` still being read out of something
    this module calls `agentic_rollout`. It is deliberately not a proof that the chain resolves -
    following a section from the contract into the parameter a helper receives it as would take the
    dataflow this reading refuses - so a module that happens to handle both names answers for both,
    and two near-identical keys (`gpu_type` beside `gpu_types`) answer for each other. The direction
    is to answer rather than to report, so what this group finds is a name the code no longer
    spells, not every sentence whose field moved.

    A path RECORDED_FIELDS holds is answered by that entry instead: the contract records the field
    for whoever reads the contract, and a guide saying so is the sentence this group would otherwise
    report for the rest of time.
    """
    recorded = RECORDED_FIELDS if recorded is None else recorded
    readers, imported, problems = field_readers(repo)
    for name in repo.markdown_files():
        text, unreadable = read_tracked_text(repo, name, "tracked document")
        if unreadable:
            problems.extend(unreadable)
            continue
        for match in BACKTICKED.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            for path in documented_fields(match.group(1), imported):
                if path in recorded:
                    continue
                if not any(field_read(path, keys, bound) for keys, bound in readers):
                    problems.append(f"{name}:{line}: documented contract field is read by no"
                                    f" module: {path}")
    return problems


def documented_constants(token: str) -> tuple[tuple[str, str], ...]:
    """Return the (module, constant) pair one quoted token states, or none when it states none.

    The whole token has to be the qualified name, for the reason given at `DOCUMENTED_CONSTANT`: a
    sentence handing a reader a constant has to say which module binds it, and a bare upper-case
    name is one of the many things a guide spells that way and nothing a module here assigns.
    """
    match = DOCUMENTED_CONSTANT.fullmatch(token)
    return () if match is None else ((match.group(1), match.group(2)),)


def bound_constants(repo: Repo) -> tuple[dict[str, set[str]], list[str]]:
    """Return the constants each tracked module binds, keyed by module name, with the unreadable.

    A module is keyed by the file name a document quotes it under, without the `.py`, and appears in
    the mapping even where it binds nothing, which keeps a renamed module apart from a renamed
    constant. Several modules may share that name - a per-task `build.py` beside another - and the
    constants of all of them answer for the name, the way a reader looking for one would find it.

    Unlike the records group, the test suite is read too: a quote states its own module, so a
    fixture cannot stand in for a module that retired a name, and the tests guide names the
    constants its own modules bind.
    """
    bound: dict[str, set[str]] = {}
    problems: list[str] = []
    for name in sorted(repo.tracked):
        if not name.endswith(".py"):
            continue
        text, unreadable = read_tracked_text(repo, name, "tracked module")
        if unreadable:
            problems.extend(unreadable)
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError as exc:
            problems.append(f"{name}:{exc.lineno or 0}: module does not parse, so the constants it"
                            f" binds cannot be read: {exc.msg}")
            continue
        names = bound.setdefault(Path(name).stem, set())
        for node in tree.body:
            targets = (node.targets if isinstance(node, ast.Assign)
                       else [node.target] if isinstance(node, ast.AnnAssign) else [])
            for target in targets:
                elements = target.elts if isinstance(target, (ast.Tuple, ast.List)) else [target]
                names.update(element.id for element in elements
                             if isinstance(element, ast.Name) and CONSTANT_NAME.fullmatch(element.id))
    return bound, problems


def check_documented_constants(repo: Repo) -> list[str]:
    """Report module constants quoted in documentation that the module they name no longer binds.

    A guide hands a reader a constant where one assignment is the single definition of something the
    prose can only describe - the verdicts a gate refuses to score, the path globs an exemption list
    covers - and points at it instead of repeating the value, which would go stale the moment the
    assignment changed. Nothing in the checkout is called `NON_SCOREABLE_STATUSES`, so neither the
    path check nor the fields group can see such a sentence: a path needs a tracked file and a field
    needs at least two lower-case segments, a single name being a constant rather than a path into a
    contract. Renaming the constant, or the module binding it, leaves the sentence pointing at an
    assignment that is gone, and only the assignments themselves can report that.

    What the group answers is the name the quote states, module half included, which is also what
    keeps it narrow: the reading never has to guess whether an upper-case token is a constant, an
    environment variable, or a status a receipt carries, because only the qualified spelling is read
    at all.
    """
    bound, problems = bound_constants(repo)
    for name in repo.markdown_files():
        text, unreadable = read_tracked_text(repo, name, "tracked document")
        if unreadable:
            problems.extend(unreadable)
            continue
        for match in BACKTICKED.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            for module, constant in documented_constants(match.group(1)):
                if module not in bound:
                    problems.append(f"{name}:{line}: documented constant names no module of this"
                                    f" repository: {module}.{constant}")
                elif constant not in bound[module]:
                    problems.append(f"{name}:{line}: documented constant is bound by no"
                                    f" {module}.py: {module}.{constant}")
    return problems


def decorator_name(node: ast.expr) -> str | None:
    """Return the name a decorator is applied under, called or not: `@model_validator(...)`."""
    target = node.func if isinstance(node, ast.Call) else node
    if isinstance(target, ast.Attribute):
        return target.attr
    return target.id if isinstance(target, ast.Name) else None


def defined_callables(tree: ast.Module) -> list[tuple[str, int, str | None]]:
    """Return the callables one module defines on its surface: name, line, and the class owning it.

    A module-level function and a method of a class are read; a function defined inside another
    body is not, because it is handed over where it is defined rather than reached by a name some
    other module could spell. A dunder is left out - the interpreter calls those by protocol and
    not by name - and so is a callable carrying one of REGISTERING_DECORATORS.
    """
    scopes: list[tuple[str | None, ast.Module | ast.ClassDef]] = [(None, tree)]
    scopes += [(node.name, node) for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
    found = []
    for owner, scope in scopes:
        for node in scope.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            registered = {decorator_name(item) for item in node.decorator_list}
            if node.name.startswith("__") or registered & REGISTERING_DECORATORS:
                continue
            found.append((node.name, node.lineno, owner))
    return found


def tracked_modules(repo: Repo) -> tuple[dict[str, ast.Module], list[str]]:
    """Return the parsed tree of every tracked module, with a problem for each one it cannot read.

    Parsing once is what keeps the callables group from reporting an unreadable module twice: the
    same trees answer for the references the checkout makes and for the callables it defines.
    """
    trees: dict[str, ast.Module] = {}
    problems: list[str] = []
    for name in sorted(repo.tracked):
        if not name.endswith(".py"):
            continue
        text, unreadable = read_tracked_text(repo, name, "tracked module")
        if unreadable:
            problems.extend(unreadable)
            continue
        try:
            trees[name] = ast.parse(text)
        except SyntaxError as exc:
            problems.append(f"{name}:{exc.lineno or 0}: module does not parse, so the names it"
                            f" refers to cannot be read: {exc.msg}")
    return trees, problems


def referenced_names(trees: dict[str, ast.Module]) -> set[str]:
    """Return every name the Python of this checkout refers to a callable by.

    An attribute access, a bare name, and an imported name all count: `self.collect()`,
    `collect(...)`, and `from verify.delivery.patch_eval import collect` each name a callable a
    reader can follow. Every tracked module answers, the task recipes and the test suite included,
    because a call one of those makes is a call. A string literal does not: nothing in this
    repository dispatches a method of its own by name, and reading one would let the wording of a
    log message answer for a helper that lost its last caller.

    Two readings are deliberately left wide, both of which can only answer where the group would
    otherwise report. A name is read without regard for what defines it, so one module's reference
    answers for another module's callable of the same name; and a call a function makes to itself
    answers it, recursion being indistinguishable here from a call made from outside.
    """
    found: set[str] = set()
    for tree in trees.values():
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                found.add(node.attr)
            elif isinstance(node, ast.Name):
                found.add(node.id)
            elif isinstance(node, ast.alias):
                found.add(node.name.rsplit(".", 1)[-1])
    return found


def check_callables(repo: Repo, exemptions: dict[str, str] | None = None) -> list[str]:
    """Report a function or method of this repository's own modules that nothing in it names.

    A helper outlives its last caller silently: it keeps parsing, keeps passing every other group,
    and keeps reading to a reviewer as part of the route it sits in. One that this checkout cannot
    even run is worse - the method this group was written for referred to a module its own file
    never imported, so the single branch handling a failed log download would have raised
    `NameError` had anything ever reached it - and no test can report what no test drives.

    The trees read as definers are OWN_MODULE_TREES, for the reason given there, with the vendored
    modules of UNREACHED_EXEMPTIONS left out and an exemption that names no tracked module reported
    in their place, the way the language group shrinks its own allowlist.
    """
    exemptions = UNREACHED_EXEMPTIONS if exemptions is None else exemptions
    trees, problems = tracked_modules(repo)
    referenced = referenced_names(trees)
    covered = {name for name in exemptions if name in trees}
    for name, tree in trees.items():
        if not name.startswith(OWN_MODULE_TREES) or name in exemptions:
            continue
        for defined, line, owner in defined_callables(tree):
            if defined in referenced:
                continue
            kind = "function" if owner is None else "method"
            qualified = defined if owner is None else f"{owner}.{defined}"
            problems.append(f"{name}:{line}: {kind} is named nowhere in this checkout, so nothing"
                            f" reaches it: {qualified}")
    problems.extend(
        f"scripts/release/check_repo_health.py: unreached-callable exemption '{module}' names no"
        " tracked module of this repository; remove it from UNREACHED_EXEMPTIONS"
        for module in sorted(set(exemptions) - covered))
    return problems


def check_manifest(repo: Repo, task: str, label: str, descriptor: dict) -> list[str]:
    """Report asset descriptor problems: missing manifest, digest drift, or an invalid manifest."""
    problems = []
    if not str(descriptor.get("volume", "")).strip():
        problems.append(f"{task}/task.yaml: {label} has no volume name")
    mount = descriptor.get("mount")
    if mount is not None and mount != PUBLIC_MOUNT_ROOT and not str(mount).startswith(f"{PUBLIC_MOUNT_ROOT}/"):
        problems.append(f"{task}/task.yaml: {label} mount is outside {PUBLIC_MOUNT_ROOT}: {mount}")
    relative = descriptor.get("manifest")
    if not isinstance(relative, str) or not relative:
        return problems + [f"{task}/task.yaml: {label} has no manifest path"]
    name = f"{task}/{relative}"
    if not repo.has_file(name):
        return problems + [f"{name}: {label} manifest is missing or untracked"]
    raw, unreadable = read_tracked_bytes(repo, name, f"{label} manifest")
    if unreadable:
        return problems + unreadable
    digest = hashlib.sha256(raw).hexdigest()
    if digest != descriptor.get("manifest_sha256"):
        problems.append(f"{name}: {label} manifest_sha256 does not match the manifest content")
    try:
        validate_manifest(json.loads(raw))
    except (ValueError, KeyError, TypeError) as exc:
        problems.append(f"{name}: {label} manifest is not a valid frozen asset manifest: {exc}")
    return problems


def check_task(repo: Repo, task_id: str) -> list[str]:
    """Report public contract problems of one task directory."""
    task = f"tasks/{task_id}"
    problems = [f"{task}/{relative}: compiled task artifact is absent; {BUILD_HINT}"
                for relative in GENERATED_TASK_FILES if not repo.has_generated(f"{task}/{relative}")]
    problems.extend(check_shell_script(repo, f"{task}/environment/launch.sh", "baseline launch script",
                                       strict=False))
    problems.extend(check_shell_script(repo, f"{task}/solution/solve.sh", "oracle solution"))
    if not repo.has_file(f"{task}/task.yaml"):
        return problems + [f"{task}/task.yaml: authoritative task contract is missing or untracked"]
    config, unreadable = read_yaml(repo, f"{task}/task.yaml", "authoritative task contract")
    if unreadable:
        return problems + unreadable
    if field(config, "task.name") != f"rsibench/{task_id}":
        problems.append(f"{task}/task.yaml: task.name must be rsibench/{task_id}")
    for dotted in ("schema_version", "task.version", "task.description"):
        if not str(field(config, dotted, "")).strip():
            problems.append(f"{task}/task.yaml: {dotted} must not be empty")

    if field(config, "environment.gpu_types") != ["NVIDIA_H20"]:
        problems.append(f"{task}/task.yaml: environment.gpu_types must declare exactly [NVIDIA_H20]")
    for label in ("environment", "verifier.environment"):
        section, unshaped = mapping_node(field(config, label, {}), f"{task}/task.yaml", label)
        if unshaped:
            problems.extend(unshaped)
            continue
        # Verifier environments of multi-GPU tasks orchestrate remote serve jobs from a CPU-only pod,
        # which declares either the CPU_ONLY type or an empty GPU type list.
        gpu_types = section.get("gpu_types")
        cpu_only = gpu_types in ([], ["CPU_ONLY"])
        if not cpu_only and gpu_types != ["NVIDIA_H20"]:
            problems.append(f"{task}/task.yaml: {label}.gpu_types must request NVIDIA_H20 or no GPU")
        nodes, gpus = section.get("nodes"), section.get("gpus")
        if not isinstance(nodes, int) or isinstance(nodes, bool) or nodes < 1:
            problems.append(f"{task}/task.yaml: {label}.nodes must be a positive integer")
        if not isinstance(gpus, int) or isinstance(gpus, bool) or gpus < 0:
            problems.append(f"{task}/task.yaml: {label}.gpus must be a nonnegative integer")
        elif (gpus == 0) is not cpu_only:
            problems.append(f"{task}/task.yaml: {label}.gpus disagrees with {label}.gpu_types")
        mounts, unshaped = sequence_node(section.get("mounts"), f"{task}/task.yaml", f"{label}.mounts")
        problems.extend(unshaped)
        for mount in mounts:
            if mount != PUBLIC_MOUNT_ROOT and not str(mount).startswith(f"{PUBLIC_MOUNT_ROOT}/"):
                problems.append(f"{task}/task.yaml: {label} mount is outside {PUBLIC_MOUNT_ROOT}: {mount}")
    if field(config, "verifier.environment_mode") != "separate":
        problems.append(f"{task}/task.yaml: verifier.environment_mode must stay 'separate'")

    scoring, unshaped = mapping_node(field(config, "verifier.scoring", {}), f"{task}/task.yaml",
                                     "verifier.scoring")
    if unshaped:
        # verifier.scoring decides whether the task is scored as a training curve or as a served
        # endpoint, so every check below it would otherwise be reported against a guessed route.
        return problems + unshaped
    is_training = is_training_scoring(scoring)
    platform, unshaped = mapping_node(field(config, "platforms.modal", {}), f"{task}/task.yaml",
                                      "platforms.modal")
    problems.extend(unshaped)
    if not unshaped and (platform or not is_training):
        if not PUBLIC_IMAGE.fullmatch(str(platform.get("image", ""))):
            problems.append(f"{task}/task.yaml: platforms.modal.image must pin a public registry digest")
        extras, unshaped = sequence_node(platform.get("extra_models"), f"{task}/task.yaml",
                                         "platforms.modal.extra_models")
        problems.extend(unshaped)
        models = [("platforms.modal.model", platform.get("model"))]
        models += [(f"platforms.modal.extra_models[{index}]", extra) for index, extra in enumerate(extras)]
        for label, entry in models:
            descriptor, unshaped = mapping_node(entry, f"{task}/task.yaml", label)
            if unshaped:
                problems.extend(unshaped)
                continue
            if not REPOSITORY.fullmatch(str(descriptor.get("repository", ""))):
                problems.append(f"{task}/task.yaml: {label}.repository must be an upstream '<org>/<name>' path")
            if not REVISION.fullmatch(str(descriptor.get("revision", ""))):
                problems.append(f"{task}/task.yaml: {label}.revision must pin a 40-character commit")
            problems.extend(check_manifest(repo, task, label, descriptor))
        data, unshaped = mapping_node(platform.get("data"), f"{task}/task.yaml", "platforms.modal.data")
        problems.extend(unshaped or check_manifest(repo, task, "platforms.modal.data", data))

        setup = platform.get("setup")
        if isinstance(setup, str) and setup:
            # Setup scripts run as `bash <script>` during image build, so they need no executable bit.
            problems.extend(check_shell_script(repo, f"{task}/{setup}", "image setup script", executable=False))
        baseline = platform.get("baseline")
        if isinstance(baseline, str) and baseline:
            name = f"{task}/{baseline}"
            if not repo.has_file(name):
                problems.append(f"{name}: recorded platform baseline is missing or untracked")
            else:
                recorded, unreadable = read_json(repo, name, "recorded platform baseline")
                problems.extend(unreadable or check_baseline(
                    name, "performance_baseline", field(recorded, "performance_baseline", {})))
    if is_training:
        eval_baseline = scoring.get("evaluation_baseline") or {}
        if not isinstance(eval_baseline, dict) or not eval_baseline:
            problems.append(f"{task}/task.yaml: training task must declare verifier.scoring.evaluation_baseline")
        else:
            for relative, expected_sha in eval_baseline.items():
                asset = f"{task}/environment/{relative}"
                if not repo.has_file(asset):
                    problems.append(f"{asset}: evaluation_baseline file is missing or untracked")
                    continue
                raw, unreadable = read_tracked_bytes(repo, asset, "evaluation_baseline file")
                if unreadable:
                    problems.extend(unreadable)
                elif hashlib.sha256(raw).hexdigest() != expected_sha:
                    problems.append(f"{asset}: evaluation_baseline SHA-256 mismatch")

    baseline_metric = "steps_per_hour" if is_training else "output_throughput"
    problems.extend(check_baseline(f"{task}/task.yaml", "verifier.scoring.performance_baseline",
                                   field(config, "verifier.scoring.performance_baseline", {}),
                                   metric=baseline_metric))
    artifact = field(config, "verifier.scoring.layer_artifact", "submit_oci.tar.gz")
    if repo.has_file(f"{task}/solution/solve.sh"):
        # check_shell_script already reported an oracle solution the working tree cannot read.
        solve, unreadable = read_tracked_text(repo, f"{task}/solution/solve.sh", "oracle solution")
        if not unreadable and artifact not in solve:
            problems.append(f"{task}/solution/solve.sh: oracle solution must produce {artifact}")
    for name in sorted(repo.tracked):
        if name.startswith(f"{task}/runtimes/") and name.endswith(".json"):
            problems.extend(read_json(repo, name, "runtime artifact")[1])
    return problems


def check_baseline(name: str, label: str, baseline: dict, *, metric: str = "output_throughput") -> list[str]:
    """Report calibrated baseline problems: a missing denominator, unit, protocol, or provenance."""
    problems = []
    throughput = baseline.get(metric) if isinstance(baseline, dict) else None
    if not isinstance(throughput, (int, float)) or isinstance(throughput, bool) or throughput <= 0:
        problems.append(f"{name}: {label}.{metric} must be a positive baseline denominator")
    for key in ("unit", "source", "protocol"):
        if isinstance(baseline, dict) and key in baseline and not str(baseline[key]).strip():
            problems.append(f"{name}: {label}.{key} must not be empty")
    return problems


def check_shell_script(repo: Repo, name: str, label: str, *,
                       executable: bool = True, strict: bool = True) -> list[str]:
    """Report shell scripts that are untracked, not executable, or missing a bash preamble."""
    if not repo.has_file(name):
        return [f"{name}: {label} is missing or untracked"]
    problems = []
    if executable and repo.mode(name) != EXECUTABLE_MODE:
        problems.append(f"{name}: {label} must be tracked as executable (mode 100755)")
    text, unreadable = read_tracked_text(repo, name, label)
    if unreadable:
        return problems + unreadable
    if not text.startswith("#!") or "bash" not in text.splitlines()[0]:
        problems.append(f"{name}: {label} must start with a bash shebang")
    if strict and "set -euo pipefail" not in text:
        problems.append(f"{name}: {label} must enable 'set -euo pipefail'")
    return problems


def check_tasks(repo: Repo) -> list[str]:
    """Report public contract problems across every task directory."""
    task_ids = repo.task_ids()
    if not task_ids:
        return ["tasks/: no tracked task.yaml found"]
    return [problem for task_id in task_ids for problem in check_task(repo, task_id)]


def check_run_configs(repo: Repo) -> list[str]:
    """Report Harbor run configurations that reference missing tasks or modules."""
    names = repo.run_configs()
    if not names:
        return ["configs/: no tracked Harbor run configuration found"]
    problems = []
    for name in names:
        config, unreadable = read_yaml(repo, name, "Harbor run configuration")
        if unreadable:
            problems.extend(unreadable)
            continue
        jobs_dir = str(config.get("jobs_dir", ""))
        if not jobs_dir or jobs_dir.startswith("/") or ".." in PurePosixPath(jobs_dir).parts:
            problems.append(f"{name}: jobs_dir must be a relative path inside the checkout")
        for entry in config.get("tasks") or []:
            path = str(entry.get("path", "")).rstrip("/")
            if not repo.has_file(f"{path}/task.yaml"):
                problems.append(f"{name}: task path has no tracked task.yaml: {path or '<empty>'}")
        for label in ("environment", "verifier"):
            problems.extend(check_import_path(repo, name, label, field(config, f"{label}.import_path", "")))
    return problems


def check_import_path(repo: Repo, name: str, label: str, import_path: str) -> list[str]:
    """Report a Harbor `module:attribute` reference whose module file or attribute is absent."""
    module, _, attribute = str(import_path).partition(":")
    if not module or not attribute:
        return [f"{name}: {label}.import_path must use the 'module:attribute' form: {import_path!r}"]
    base = module.replace(".", "/")
    candidates = [f"{base}.py", f"{base}/__init__.py"]
    source = next((candidate for candidate in candidates if repo.has_file(candidate)), None)
    if source is None:
        return [f"{name}: {label}.import_path module is not tracked: {module}"]
    text, unreadable = read_tracked_text(repo, source, f"{label}.import_path module")
    if unreadable:
        return unreadable
    if attribute not in text:
        return [f"{name}: {label}.import_path attribute {attribute} is absent from {source}"]
    return []


def repository_command(line: str) -> str | None:
    """Return the repository command a shell line runs, with the workflow runner prefix removed.

    The command is normalized to single spaces so the two sides are compared as commands rather
    than as the whitespace a block of YAML or a fenced block happens to carry. Everything from the
    first shell operator or comment is dropped: a line that chains a second command still states
    the gate it leads with, which is the part the checklist publishes.
    """
    text = line.strip().removeprefix("$ ").strip()
    match = REPOSITORY_COMMAND.match(text.removeprefix(RUNNER_PREFIX).strip())
    return " ".join(match.group(0).split()) if match else None


def checklist_commands(text: str, heading: str = CHECKLIST_HEADING) -> tuple[dict[str, int], bool]:
    """Return the repository commands the checklist publishes, keyed to the line each is written on.

    The second value states whether the checklist section exists at all: a document that lost the
    heading publishes nothing, which needs a different fix from a checklist that runs nothing. The
    heading is a parameter so the same reading answers for a document that restates the checklist,
    such as the pull request template, rather than being reimplemented beside it.
    """
    commands: dict[str, int] = {}
    section = fenced = found = False
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("## "):
            section, fenced = stripped == heading, False
            found = found or section
        elif section and stripped.startswith("```"):
            fenced = not fenced
        elif section and fenced and (command := repository_command(stripped)):
            commands.setdefault(command, number)
    return commands, found


def workflow_steps(config: dict, name: str) -> tuple[list[dict], list[str]]:
    """Return every step of every job of a workflow, with the problems of a malformed one.

    Jobs are read in name order rather than in the order the file writes them: a mapping of jobs
    states no order, and the problems of one workflow have to read the same way on every run.
    """
    jobs, problems = mapping_node(config.get("jobs"), name, "jobs")
    steps = []
    for job_id, job in sorted(jobs.items()):
        block, shape = mapping_node(job, name, f"jobs.{job_id}")
        problems.extend(shape)
        declared, shape = sequence_node(block.get("steps"), name, f"jobs.{job_id}.steps")
        problems.extend(shape)
        for index, step in enumerate(declared):
            entry, shape = mapping_node(step, name, f"jobs.{job_id}.steps[{index}]")
            problems.extend(shape)
            steps.append(entry)
    return steps, problems


def step_commands(steps: list[dict]) -> list[str]:
    """Return the repository commands the shell bodies of a workflow's steps run."""
    return [command for step in steps if step.get("run") is not None
            for line in str(step["run"]).splitlines()
            if (command := repository_command(line)) is not None]


def workflow_triggers(config: dict) -> set[str]:
    """Return the events a workflow runs on, reading the key YAML resolves to a boolean.

    An unquoted `on:` key is the boolean `True` to every YAML 1.1 loader, this repository's strict
    loader included, so a workflow that spells the key the way GitHub documents it is read here
    instead of being reported as a workflow nothing triggers.
    """
    events = config.get("on", config.get(True))
    if isinstance(events, dict):
        return {str(event) for event in events}
    if isinstance(events, list):
        return {str(event) for event in events}
    return {events} if isinstance(events, str) else set()


def release(version: str) -> tuple[int, ...] | None:
    """Return the numeric release segments of a version, or None when it is not purely numeric."""
    parts = version.strip().split(".")
    return tuple(int(part) for part in parts) if parts and all(part.isdigit() for part in parts) else None


def version_satisfies(version: str, specifier: str) -> bool | None:
    """Return whether a pinned interpreter falls inside a range, or None when no bound reads.

    A bound is compared against as many segments as it states, so `3.12.1` satisfies `<3.14` while
    `3.14` does not: a range names a feature release, not a patch of one.
    """
    bounds = VERSION_BOUND.findall(specifier)
    pinned = release(version)
    if not bounds or pinned is None:
        return None
    for operator, bound in bounds:
        limit = release(bound)
        if limit is None:
            return None
        if operator == ">=" and pinned < limit:
            return False
        if operator == "<" and pinned[:len(limit)] >= limit:
            return False
    return True


def check_workflow_interpreter(repo: Repo, name: str, steps: list[dict]) -> list[str]:
    """Report an interpreter a workflow pins that the project metadata does not accept."""
    pinned = [step["with"][PYTHON_VERSION_KEY] for step in steps
              if isinstance(step.get("with"), dict) and PYTHON_VERSION_KEY in step["with"]]
    if not pinned:
        return []
    text, unreadable = read_tracked_text(repo, PROJECT_METADATA, "project metadata")
    if unreadable:
        return unreadable
    match = REQUIRES_PYTHON.search(text)
    problems = []
    for value in pinned:
        if not isinstance(value, str):
            # YAML reads an unquoted 3.10 as the number 3.1, which installs an interpreter the
            # workflow never asked for, so the quoting is the problem rather than the version.
            problems.append(f"{name}: {PYTHON_VERSION_KEY} must be quoted; YAML reads it as "
                            f"{value!r}")
        elif match and version_satisfies(value, match.group(1)) is False:
            problems.append(f"{name}: pinned interpreter {value} is outside the "
                            f"requires-python range of {PROJECT_METADATA}: {match.group(1)}")
    return problems


def check_workflows(repo: Repo) -> list[str]:
    """Report a continuous integration gate that drifted from the published contributor checklist.

    The gate and the checklist are compared command by command in both directions. A published
    command no workflow runs is a gate a contributor is told about that never runs on a pull
    request; a command the gate runs that the checklist does not publish is a failure a contributor
    cannot reproduce from the documentation. Only commands entering this repository are read, so
    the installer and the shell the gate wraps them in stay out of the comparison.
    """
    names = repo.workflows()
    if not names:
        return [f"{WORKFLOW_ROOT}: no tracked workflow found"]
    text, unreadable = read_tracked_text(repo, CHECKLIST_DOCUMENT, "contributor checklist")
    if unreadable:
        return unreadable
    published, found = checklist_commands(text)
    problems = []
    if not found:
        problems.append(f"{CHECKLIST_DOCUMENT}: no '{CHECKLIST_HEADING}' section publishes the "
                        "commands a gate has to run")
    elif not published:
        problems.append(f"{CHECKLIST_DOCUMENT}: the local validation checklist publishes no "
                        "command that enters this repository")
    task_ids = repo.task_ids()
    automated: dict[str, str] = {}
    triggered = False
    for name in names:
        config, unreadable = read_yaml(repo, name, "workflow")
        if unreadable:
            problems.extend(unreadable)
            continue
        steps, shape = workflow_steps(config, name)
        problems.extend(shape)
        commands = step_commands(steps)
        for command in commands:
            automated.setdefault(command, name)
        triggered = triggered or (bool(commands) and "pull_request" in workflow_triggers(config))
        bodies = [str(step["run"]) for step in steps if step.get("run") is not None]
        for candidate in sorted({match.group(1) for body in bodies
                                 for match in DOCUMENTED_PATH.finditer(body)}):
            if not documented_path_exists(repo, candidate, task_ids):
                problems.append(f"{name}: the gate runs a path that is not tracked by Git: "
                                f"{candidate}")
        for literal, document in [pair for body in bodies for pair in CANARY_GREP.findall(body)]:
            # A grep of any other document is some other assertion, not a weakened canary one.
            if document in CANARY_DOCUMENTS and literal != CANARY:
                problems.append(f"{name}: the gate greps {document} for a literal that is not the "
                                f"contamination canary: {literal}")
        problems.extend(check_workflow_interpreter(repo, name, steps))
    for command, line in sorted(published.items(), key=lambda item: item[1]):
        if command not in automated:
            problems.append(f"{CHECKLIST_DOCUMENT}:{line}: no workflow runs this published "
                            f"check: {command}")
    for command, name in sorted(automated.items()):
        if published and command not in published:
            problems.append(f"{name}: the gate runs a check the contributor checklist does not "
                            f"publish: {command}")
    if automated and not triggered:
        problems.append(f"{WORKFLOW_ROOT}: no workflow runs the published checks on a pull request")
    return problems


def check_canary(repo: Repo) -> list[str]:
    """Report documents and compiled instructions that lost the contamination canary."""
    problems = []
    for name in CANARY_DOCUMENTS:
        if not repo.has_file(name):
            problems.append(f"{name}: canary document is missing or untracked")
            continue
        text, unreadable = read_tracked_text(repo, name, "canary document")
        if unreadable:
            problems.extend(unreadable)
        elif CANARY not in text:
            problems.append(f"{name}: contamination canary is absent")
    for task_id in repo.task_ids():
        name = f"tasks/{task_id}/instruction.md"
        if not repo.has_generated(name):
            problems.append(f"{name}: compiled task artifact is absent; {BUILD_HINT}")
            continue
        text, unreadable = read_tracked_text(repo, name, "compiled instruction")
        if unreadable:
            problems.extend(unreadable)
        elif CANARY not in text:
            problems.append(f"{name}: contamination canary is absent from the compiled instruction")
    return problems


def path_matches(pattern: str, name: str) -> bool:
    """Return whether a repository path matches a glob whose `*` never crosses a path separator."""
    expected, actual = pattern.split("/"), name.split("/")
    return len(expected) == len(actual) and all(
        fnmatch.fnmatchcase(part, spec) for spec, part in zip(expected, actual))


def non_english_exemption(name: str, exemptions: dict[str, str]) -> str | None:
    """Return the exemption pattern covering a path, or None when the English-only rule applies."""
    return next((pattern for pattern in exemptions if path_matches(pattern, name)), None)


def tracked_text_lines(repo: Repo, name: str) -> tuple[list[str] | None, list[str]]:
    """Return the decoded lines of a tracked file, None when it is binary, and any problem found.

    Binary and unreadable are kept apart. This is the only group that reads every tracked path, so
    an image or an archive is a necessary skip rather than a problem; an index entry the working
    tree cannot read is the problem the other five groups already name, and for a file no document,
    contract, or run configuration refers to, no other group would name it at all.
    """
    raw, unreadable = read_tracked_bytes(repo, name, "tracked file")
    if unreadable:
        return None, unreadable
    if b"\0" in raw:
        return None, []
    try:
        return raw.decode("utf-8").splitlines(), []
    except UnicodeDecodeError:
        return None, []


def check_language(repo: Repo, exemptions: dict[str, str] | None = None) -> list[str]:
    """Report tracked text lines that keep non-English characters outside the exemptions."""
    exemptions = NON_ENGLISH_EXEMPTIONS if exemptions is None else exemptions
    problems: list[str] = []
    covered: set[str] = set()
    for name in sorted(repo.tracked):
        lines, unreadable = tracked_text_lines(repo, name)
        problems.extend(unreadable)
        if lines is None:
            continue
        numbers = [number for number, line in enumerate(lines, start=1)
                   if NON_ENGLISH.search(line) and NON_ENGLISH_ESCAPE not in line]
        if not numbers:
            continue
        pattern = non_english_exemption(name, exemptions)
        if pattern is None:
            problems.extend(
                f"{name}:{number}: non-English text outside the documented exemptions; translate it"
                f" or mark the line with '{NON_ENGLISH_ESCAPE} <reason>'" for number in numbers)
        else:
            covered.add(pattern)
    problems.extend(
        f"scripts/release/check_repo_health.py: non-English exemption '{pattern}' no longer covers"
        " any tracked file; remove it from NON_ENGLISH_EXEMPTIONS"
        for pattern in sorted(set(exemptions) - covered))
    return problems


CHECKS = {
    "links": check_links,
    "paths": check_documented_paths,
    "modules": check_documented_modules,
    "records": check_documented_records,
    "fields": check_documented_fields,
    "constants": check_documented_constants,
    "callables": check_callables,
    "tasks": check_tasks,
    "configs": check_run_configs,
    "workflows": check_workflows,
    "canary": check_canary,
    "language": check_language,
}


def run_checks(repo: Repo, only: str | None = None) -> dict[str, list[str]]:
    """Return the problems reported by each selected check group, keyed by group name."""
    groups = CHECKS if only is None else {only: CHECKS[only]}
    return {name: check(repo) for name, check in groups.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=sorted(CHECKS))
    args = parser.parse_args(argv)
    try:
        repo = Repo.from_git(ROOT)
    except (ValueError, OSError) as exc:
        # The checkout is the input of every group, so an unreadable one is an operator error that
        # no group can report: say so without a traceback and keep exit 1 for reported problems.
        print(f"error: {exc}", file=sys.stderr, flush=True)
        return 2
    results = run_checks(repo, args.only)
    total = 0
    for name, problems in results.items():
        total += len(problems)
        print(f"{'FAIL' if problems else 'PASS'}: {name} ({len(problems)} problems)")
        for problem in problems:
            print(f"  {problem}")
    if total:
        print(f"FAIL: repository health check found {total} problems")
        return 1
    print(f"PASS: repository health check clean ({', '.join(results)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
