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
  tasks    Every `tasks/<task>/task.yaml` keeps the public contract: the required task files, a
           digest-pinned public image, a pinned 40-character model revision, frozen asset
           manifests whose digests match `runtimes/`, public mount prefixes, a positive
           calibrated baseline, and an executable oracle solution. Compiled artifacts are
           generated rather than tracked, so run `python -m schemas.build tasks/*/` first.
  configs  Every Harbor run configuration points at tracked task directories, importable
           environment and verifier modules, and a relative jobs directory.
  canary   The contamination canary stays in the documents and in all compiled instructions.
  language Every tracked text file keeps the English-only rule of CONTRIBUTING.md: no CJK or
           fullwidth characters outside the exemptions documented in NON_ENGLISH_EXEMPTIONS or a
           line carrying a `non-english-ok: <reason>` marker. Exemptions that no longer cover any
           file are reported too, so the allowlist shrinks as translations land.

Arguments:
  --only  Run a single check group (links, paths, tasks, configs, canary, language); default runs all.

Problems are printed one per line as `<path>[:<line>]: <description>` and the exit code is 1 when
any group reports a problem, so continuous integration and the contributor checklist can gate on it.
Example: python scripts/release/check_repo_health.py
"""
from __future__ import annotations

import argparse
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
from schemas.build import StrictYamlError, load_yaml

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
TASK_YAML = re.compile(r"tasks/([^/]+)/task\.yaml$")
RUN_CONFIG = re.compile(r"configs/harbor-[\w.-]+\.ya?ml$")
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


def read_yaml(repo: "Repo", name: str) -> tuple[dict, list[str]]:
    """Return the mapping of one tracked YAML file, or the problem explaining why it does not load."""
    try:
        return load_yaml(repo.root / name), []
    except (StrictYamlError, OSError):
        return {}, [f"{name}: file does not load as a strict YAML mapping"]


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
        listing = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=root).decode()
        tracked = {}
        for entry in listing.split("\0"):
            if entry:
                stage, _, name = entry.partition("\t")
                tracked[name] = int(stage.split()[0], 8)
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
        return (self.root / name).read_text()

    def read_bytes(self, name: str) -> bytes:
        return (self.root / name).read_bytes()

    def markdown_files(self) -> list[str]:
        return [name for name in sorted(self.tracked) if name.endswith(".md")]

    def task_ids(self) -> list[str]:
        return sorted(match.group(1) for name in self.tracked if (match := TASK_YAML.fullmatch(name)))

    def run_configs(self) -> list[str]:
        return sorted(name for name in self.tracked if RUN_CONFIG.fullmatch(name))


def check_links(repo: Repo) -> list[str]:
    """Report relative markdown links that point at untracked paths or missing headings."""
    problems = []
    anchors: dict[str, set[str]] = {}
    for name in repo.markdown_files():
        text = repo.read_text(name)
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
                        anchors[resolved] = heading_anchors(repo.read_text(resolved))
                    if anchor not in anchors[resolved]:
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
        text = repo.read_text(name)
        for match in DOCUMENTED_PATH.finditer(text):
            candidate = match.group(1)
            if not documented_path_exists(repo, candidate, task_ids):
                line = text.count("\n", 0, match.start()) + 1
                problems.append(f"{name}:{line}: documented path is not tracked by Git: {candidate}")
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
    raw = repo.read_bytes(name)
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
    config, unreadable = read_yaml(repo, f"{task}/task.yaml")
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
        section = field(config, label, {})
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
        for mount in section.get("mounts") or []:
            if mount != PUBLIC_MOUNT_ROOT and not str(mount).startswith(f"{PUBLIC_MOUNT_ROOT}/"):
                problems.append(f"{task}/task.yaml: {label} mount is outside {PUBLIC_MOUNT_ROOT}: {mount}")
    if field(config, "verifier.environment_mode") != "separate":
        problems.append(f"{task}/task.yaml: verifier.environment_mode must stay 'separate'")

    scoring = field(config, "verifier.scoring", {})
    is_training = (
        bool(scoring.get("training_kind"))
        or scoring.get("verifier") == "verify.training.train_verifier:TrainVerifier"
    )
    platform = field(config, "platforms.modal", {})
    if platform or not is_training:
        if not PUBLIC_IMAGE.fullmatch(str(platform.get("image", ""))):
            problems.append(f"{task}/task.yaml: platforms.modal.image must pin a public registry digest")
        models = [("platforms.modal.model", platform.get("model") or {})]
        models += [(f"platforms.modal.extra_models[{index}]", extra)
                   for index, extra in enumerate(platform.get("extra_models") or [])]
        for label, descriptor in models:
            if not REPOSITORY.fullmatch(str(descriptor.get("repository", ""))):
                problems.append(f"{task}/task.yaml: {label}.repository must be an upstream '<org>/<name>' path")
            if not REVISION.fullmatch(str(descriptor.get("revision", ""))):
                problems.append(f"{task}/task.yaml: {label}.revision must pin a 40-character commit")
            problems.extend(check_manifest(repo, task, label, descriptor))
        problems.extend(check_manifest(repo, task, "platforms.modal.data", platform.get("data") or {}))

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
                elif hashlib.sha256(repo.read_bytes(asset)).hexdigest() != expected_sha:
                    problems.append(f"{asset}: evaluation_baseline SHA-256 mismatch")

    baseline_metric = "steps_per_hour" if is_training else "output_throughput"
    problems.extend(check_baseline(f"{task}/task.yaml", "verifier.scoring.performance_baseline",
                                   field(config, "verifier.scoring.performance_baseline", {}),
                                   metric=baseline_metric))
    artifact = field(config, "verifier.scoring.layer_artifact", "submit_oci.tar.gz")
    if repo.has_file(f"{task}/solution/solve.sh"):
        if artifact not in repo.read_text(f"{task}/solution/solve.sh"):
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
    text = repo.read_text(name)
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
        config, unreadable = read_yaml(repo, name)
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
    if attribute not in repo.read_text(source):
        return [f"{name}: {label}.import_path attribute {attribute} is absent from {source}"]
    return []


def check_canary(repo: Repo) -> list[str]:
    """Report documents and compiled instructions that lost the contamination canary."""
    problems = []
    for name in CANARY_DOCUMENTS:
        if not repo.has_file(name):
            problems.append(f"{name}: canary document is missing or untracked")
        elif CANARY not in repo.read_text(name):
            problems.append(f"{name}: contamination canary is absent")
    for task_id in repo.task_ids():
        name = f"tasks/{task_id}/instruction.md"
        if not repo.has_generated(name):
            problems.append(f"{name}: compiled task artifact is absent; {BUILD_HINT}")
        elif CANARY not in repo.read_text(name):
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


def tracked_text_lines(repo: Repo, name: str) -> list[str] | None:
    """Return the decoded lines of a tracked file, or None when it is binary or unreadable."""
    try:
        raw = repo.read_bytes(name)
    except OSError:
        return None
    if b"\0" in raw:
        return None
    try:
        return raw.decode().splitlines()
    except UnicodeDecodeError:
        return None


def check_language(repo: Repo, exemptions: dict[str, str] | None = None) -> list[str]:
    """Report tracked text lines that keep non-English characters outside the exemptions."""
    exemptions = NON_ENGLISH_EXEMPTIONS if exemptions is None else exemptions
    problems: list[str] = []
    covered: set[str] = set()
    for name in sorted(repo.tracked):
        lines = tracked_text_lines(repo, name)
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
    "tasks": check_tasks,
    "configs": check_run_configs,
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
    results = run_checks(Repo.from_git(ROOT), args.only)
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
