"""Compiler from task.yaml to task.toml, tests/verifier-config.json, and instruction.md.

Development usage (operates only on directories containing task.yaml):

    python -m schemas.build tasks/infer-qwen3p8-27b          # generate/overwrite
    python -m schemas.build --check tasks/infer-qwen3p8-27b  # verify without writing
    python -m schemas.build tasks/*/                         # compile all tasks
    python -m schemas.build --clean tasks/*/                 # remove generated files

Runtime entrypoints compile into isolated snapshots via schemas.run_config
without mutating source task directories.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

import yaml

from schemas.performance_baseline import validate_performance_baseline

TRAINING_VERIFIER = "verify.training.train_verifier:TrainVerifier"
# Check mode reports a missing artifact, which on a fresh checkout is every artifact: the generated
# files are untracked by design, so the absence is the normal state before the first compile rather
# than drift. The problem therefore names the command that produces them, the way the repository
# health check names it for the same files.
UNCOMPILED = "missing, cannot compare under --check; run 'python -m schemas.build {task_dir}' to compile it"

# ---------------------------------------------------------------------------
# Strict YAML loading with explicit validation errors
# ---------------------------------------------------------------------------


class StrictYamlError(ValueError):
    """Raised when task.yaml violates strict YAML loading rules."""


class _StrictLoader(yaml.SafeLoader):
    def compose_node(self, parent: Any, index: Any) -> Any:
        event = self.peek_event()
        if isinstance(event, yaml.events.AliasEvent):
            raise StrictYamlError(
                f"YAML alias '*{event.anchor}' is forbidden "
                f"(line {event.start_mark.line + 1})."
            )
        if getattr(event, "anchor", None):
            raise StrictYamlError(
                f"YAML anchor '&{event.anchor}' is forbidden "
                f"(line {event.start_mark.line + 1})."
            )
        return super().compose_node(parent, index)

    def construct_mapping(self, node: Any, deep: bool = False) -> dict[str, Any]:
        seen: set[str] = set()
        for key_node, _value_node in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                raise StrictYamlError(
                    f"YAML merge key '<<' is forbidden "
                    f"(line {key_node.start_mark.line + 1})."
                )
            key = self.construct_object(key_node, deep=True)
            if not isinstance(key, str):
                raise StrictYamlError(
                    f"Non-string mapping key {key!r} "
                    f"(line {key_node.start_mark.line + 1})."
                )
            if key in seen:
                raise StrictYamlError(
                    f"Duplicate key {key!r} (line {key_node.start_mark.line + 1})."
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


class _Ref:
    """Payload for ``!ref dotted.path`` intra-file references resolved by _resolve_refs.

    Distinct from runtime ``${VAR}`` interpolation: !ref is resolved at build
    time, whereas ${VAR} is passed through to Harbor for host-side expansion.
    """

    __slots__ = ("path",)

    def __init__(self, path: str) -> None:
        self.path = path


_StrictLoader.add_constructor(
    "!ref", lambda loader, node: _Ref(loader.construct_scalar(node))
)


# Narrow YAML 1.1 implicit typing: only true/false parse as bool (yes/no/on/off
# remain strings), and unquoted dates remain strings.
_DROPPED_TAGS = frozenset(
    {"tag:yaml.org,2002:bool", "tag:yaml.org,2002:timestamp", "tag:yaml.org,2002:value"}
)
_StrictLoader.yaml_implicit_resolvers = {
    prefix: [(tag, regexp) for tag, regexp in resolvers if tag not in _DROPPED_TAGS]
    for prefix, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_StrictLoader.add_implicit_resolver(
    "tag:yaml.org,2002:bool", re.compile(r"^(?:true|false)$"), list("tf")
)


def yaml_error_detail(exc: yaml.YAMLError) -> str:
    """Render a parser error on one line: what the parser refused, where, and what it was reading.

    PyYAML renders a marked error over five lines with a caret under the offending column, which
    reads well on its own but not where one rejection must stay one line, such as the per-line
    problem report of ``scripts/release/check_repo_health.py``. The problem, its position, and the
    construct the parser was in are folded into the shape the strict loader uses for its own
    rejections, which keeps the line number an author needs in order to fix the file.
    """
    if not isinstance(exc, yaml.MarkedYAMLError):
        return " ".join(str(exc).split())
    detail = exc.problem or "the document could not be parsed"
    if exc.problem_mark is not None:
        detail += f" (line {exc.problem_mark.line + 1}, column {exc.problem_mark.column + 1})"
    if exc.context:
        detail += f", {exc.context}"
        if exc.context_mark is not None:
            detail += f" from line {exc.context_mark.line + 1}"
    return detail


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    return load_yaml_text(path.read_text(encoding="utf-8"), str(path))


def load_yaml_text(text: str, label: str) -> dict[str, Any]:
    """Load strict YAML from text already read, naming ``label`` as its source in each rejection.

    A caller that holds the text parses it here instead of handing a path back to ``load_yaml``:
    the repository health check reads the bytes itself to report an unreadable or non-UTF-8 file in
    the wording its other groups use, so a file is read once and the two readers cannot disagree
    about its content.
    """
    try:
        data = yaml.load(text, Loader=_StrictLoader)
    except yaml.YAMLError as exc:
        raise StrictYamlError(f"{label}: invalid YAML: {yaml_error_detail(exc)}") from exc
    if not isinstance(data, dict):
        raise StrictYamlError(
            f"{label}: top level must be a mapping, got {type(data).__name__}."
        )
    return _resolve_refs(data)


def is_training_scoring(scoring: dict[str, Any]) -> bool:
    """Report whether a ``verifier.scoring`` block declares the training contract.

    Training tasks are graded by TrainVerifier over a training curve instead of a served
    endpoint, so they carry no ``platforms`` section and no inference serving topology.
    """
    return bool(scoring.get("training_kind")) or scoring.get("verifier") == TRAINING_VERIFIER


def _resolve_refs(root: dict[str, Any]) -> dict[str, Any]:
    """Resolve ``!ref`` dotted paths via deep copy; reject unknown or cyclic references."""
    resolving: set[str] = set()

    def lookup(path: str) -> Any:
        node: Any = root
        for part in path.split("."):
            if isinstance(node, _Ref):
                node = resolve(node)
            if isinstance(node, list):
                node = node[int(part)]
            elif isinstance(node, dict) and part in node:
                node = node[part]
            else:
                raise StrictYamlError(f"!ref unknown path: {path}")
        return node

    def resolve(value: Any) -> Any:
        if isinstance(value, _Ref):
            if value.path in resolving:
                raise StrictYamlError(f"!ref cyclic reference: {value.path}")
            resolving.add(value.path)
            try:
                return copy.deepcopy(resolve(lookup(value.path)))
            finally:
                resolving.discard(value.path)
        if isinstance(value, dict):
            return {key: resolve(item) for key, item in value.items()}
        if isinstance(value, list):
            return [resolve(item) for item in value]
        return value

    return resolve(root)


# ---------------------------------------------------------------------------
# TOML value serialization for task.toml
# ---------------------------------------------------------------------------

# TOML bare keys. A dotted key would read back as a nested table and a key with
# a space or a quote would not read back at all, so both are rejected instead of
# emitted: task.toml must mean exactly what task.yaml says.
_BARE_KEY = re.compile(r"[A-Za-z0-9_-]+")


def _toml_key(key: Any) -> str:
    if not isinstance(key, str) or not _BARE_KEY.fullmatch(key):
        raise ValueError(
            f"Key {key!r} cannot be emitted into task.toml: a key compiled into "
            "Harbor task metadata must be a TOML bare key ([A-Za-z0-9_-]+), "
            "otherwise the generated file no longer reads back as task.yaml "
            "declared it. Rename the key, or move the mapping under "
            "verifier.scoring, which is emitted as JSON."
        )
    return key


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        if "\n" in value:
            return _toml_multiline(value)
        # TOML basic-string escapes cover JSON string output; reuse json.dumps.
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, dict):
        entries = ", ".join(
            f"{_toml_key(key)} = {_toml_value(item)}" for key, item in value.items()
        )
        return "{ " + entries + " }"
    raise TypeError(f"Unsupported TOML value type: {type(value).__name__}")


def _toml_multiline(value: str) -> str:
    """Serialize multiline strings as TOML triple-quoted literals."""
    if "'''" in value or not value.endswith("\n"):
        raise ValueError(
            "Multiline string cannot be emitted as a TOML literal (contains "
            "''' or lacks trailing newline); adjust the YAML content."
        )
    return "'''\n" + value + "'''"


def emit_task_toml(cfg: dict[str, Any]) -> str:
    lines: list[str] = []

    def kv(key: str, value: Any) -> None:
        lines.append(f"{_toml_key(key)} = {_toml_value(value)}")

    def section(header: str, table: dict[str, Any], skip: tuple[str, ...] = ()) -> None:
        lines.append("")
        lines.append(f"[{header}]")
        for key, value in table.items():
            if key not in skip:
                kv(key, value)

    def env_section(header: str, table: dict[str, Any]) -> None:
        """Emit explicitly configured runtime environment variables."""
        env = table.get("env", {})
        if env:
            section(f"{header}.env", env)

    kv("schema_version", cfg["schema_version"])
    if "artifacts" in cfg:
        lines.append("artifacts = [")
        for artifact in cfg["artifacts"]:
            lines.append(f"  {_toml_value(artifact)},")
        lines.append("]")

    section("task", cfg["task"])
    if "metadata" in cfg:
        section("metadata", cfg["metadata"])
    environment = cfg["environment"]
    section(
        "environment",
        environment,
        skip=("env", "mounts", "nodes"),
    )
    env_section("environment", environment)
    if "agent" in cfg:
        section("agent", cfg["agent"])

    verifier = cfg.get("verifier", {})
    if verifier:
        section("verifier", verifier, skip=("environment", "collect", "scoring"))
        verifier_env = verifier.get("environment")
        if verifier_env is not None:
            section(
                "verifier.environment",
                verifier_env,
                skip=("env", "mounts", "nodes"),
            )
            env_section("verifier.environment", verifier_env)
        for collect in verifier.get("collect", ()):
            lines.append("")
            lines.append("[[verifier.collect]]")
            for key, value in collect.items():
                kv(key, value)

    return "\n".join(lines) + "\n"


def emit_verifier_config(cfg: dict[str, Any]) -> str | None:
    verifier_config = cfg.get("verifier", {}).get("scoring")
    if verifier_config is None:
        return None
    return json.dumps(verifier_config, indent=2, ensure_ascii=False) + "\n"


# ---------------------------------------------------------------------------
# Build and semantic diffing
# ---------------------------------------------------------------------------


def _diff_paths(old: Any, new: Any, prefix: str = "") -> list[str]:
    """Locate structural differences between two parsed trees as human-readable paths."""
    if type(old) is not type(new):
        return [f"{prefix or '<root>'}: {type(old).__name__} → {type(new).__name__}"]
    if isinstance(old, dict):
        out: list[str] = []
        for key in old.keys() | new.keys():
            where = f"{prefix}.{key}" if prefix else key
            if key not in new:
                out.append(f"{where}: only in existing file")
            elif key not in old:
                out.append(f"{where}: only in generated output")
            else:
                out.extend(_diff_paths(old[key], new[key], where))
        return out
    if isinstance(old, list):
        if len(old) != len(new):
            return [f"{prefix}: length {len(old)} -> {len(new)}"]
        out = []
        for index, (o, n) in enumerate(zip(old, new)):
            out.extend(_diff_paths(o, n, f"{prefix}[{index}]"))
        return out
    if old != new:
        return [f"{prefix}: {old!r} → {new!r}"]
    return []


# Collector is a delivery-protocol script; embed it here without adding it to benchmark payloads.
_OCI_COLLECTOR = Path(__file__).resolve().parents[1] / "verify" / "delivery" / "collect_oci_layer.py"


def _oci_collect_command(scoring: dict[str, Any]) -> str:
    """Render the shared OCI collector as an inline heredoc collect command for the agent job."""
    script = _OCI_COLLECTOR.read_text(encoding="utf-8")
    if "\nPY\n" in script:
        raise ValueError(f"{_OCI_COLLECTOR} contains heredoc terminator PY")
    return (
        "set -euo pipefail\n"
        f"REPO=\"${{HARBOR_ENGINE_REPO:-{scoring['engine_repo']}}}\"\n"
        "OUT=\"${HARBOR_PATCH_OUTPUT_DIR:-/logs/submission}\"\n"
        f"PYTHON_BIN=\"${{HARBOR_PATCH_PYTHON:-{scoring['python']}}}\"\n"
        "BASELINE_TREE_FILE=\"${HARBOR_BASELINE_TREE_FILE:-/tmp/.harbor-git-baseline-tree}\"\n"
        f"\"$PYTHON_BIN\" - \"$REPO\" \"$OUT\" \"$BASELINE_TREE_FILE\" {scoring['layer_artifact']} <<'PY'\n"
        f"{script}"
        "PY\n"
    )

def _materialize(cfg: dict[str, Any]) -> dict[str, Any]:
    """Derive delivery artifacts and service topology without platform job requests."""
    if "prose" in cfg:
        raise ValueError("prose is no longer supported")
    wire = copy.deepcopy(cfg)

    def derive(env):
        return int(env.pop("nodes", 1)), int(env["gpus"])

    # Derive artifacts from either layer_artifact (default OCI layer) or patch_artifact (legacy Git patch).
    scoring = wire.get("verifier", {}).get("scoring", {})
    layer = scoring.get("layer_artifact")
    patch = scoring.get("patch_artifact")
    if layer and patch:
        raise ValueError("verifier.scoring must set only one of layer_artifact or patch_artifact")
    artifact = layer or patch
    if artifact and "artifacts" not in wire:
        wire["artifacts"] = [
            {"source": f"/logs/submission/{artifact}", "destination": artifact},
            {
                "source": "/logs/submission/patch-metadata.json",
                "destination": "patch-metadata.json",
            },
        ]
    # Derive the collect hook for OCI-layer tasks from the shared collector.
    if layer and "collect" not in wire["verifier"]:
        wire["verifier"]["collect"] = [
            {"timeout_sec": 300.0, "user": "root", "command": _oci_collect_command(scoring)}
        ]

    nodes, gpus = derive(wire["environment"])
    verifier_env = wire.get("verifier", {}).get("environment")
    if verifier_env is not None:
        derive(verifier_env)

    vc = wire.get("verifier", {}).get("scoring")
    if vc is not None and "serve_node_count" not in vc:
        ordered: dict[str, Any] = {}
        for key, value in vc.items():
            ordered[key] = value
            if key == "service_label":
                ordered["serve_node_count"] = nodes
                ordered["serve_gpus_per_node"] = gpus
        wire["verifier"]["scoring"] = ordered
    return wire


def build_task(task_dir: Path, *, check: bool) -> list[str]:
    """Compile one task directory; return a list of issues (empty on success)."""
    cfg = load_yaml(task_dir / "task.yaml")
    scoring = cfg.get("verifier", {}).get("scoring")
    if scoring is not None:
        validate_performance_baseline(scoring)
    wire = _materialize(cfg)
    problems: list[str] = []

    outputs: list[tuple[Path, str, str]] = []  # (path, content, parse format)
    outputs.append((task_dir / "task.toml", emit_task_toml(wire), "toml"))
    verifier_config_text = emit_verifier_config(wire)
    if verifier_config_text is not None:
        outputs.append(
            (task_dir / "tests" / "verifier-config.json", verifier_config_text, "json")
        )
    # instruction.md shares the same build lifecycle as task.toml and verifier-config.json.
    from schemas.instruction_template import render_from_config as render_instruction

    instruction_text = render_instruction(cfg)
    if instruction_text is not None:
        outputs.append((task_dir / "instruction.md", instruction_text, "md"))

    for path, text, fmt in outputs:
        if fmt == "md":
            # Free-form Markdown: no parser normalizes it, so check mode compares the
            # rendered text byte for byte. A hand-edited instruction.md is a drift the
            # task contract forbids, and --check is where it has to surface.
            if not check:
                path.write_text(text, encoding="utf-8")
                print(f"{path}: generated from task.yaml")
            elif not path.exists():
                problems.append(f"{path}: {UNCOMPILED.format(task_dir=task_dir)}")
            elif path.read_text(encoding="utf-8") != text:
                problems.append(f"{path}: differs from the instruction rendered from task.yaml")
            continue
        parse = tomllib.loads if fmt == "toml" else json.loads
        # Parse generated output back to guard against emitter bugs.
        parsed = parse(text)
        drifts: list[str] = []
        if path.exists():
            existing = parse(path.read_text(encoding="utf-8"))
            drifts = [f"{path}: semantic drift {d}" for d in _diff_paths(existing, parsed)]
        if check:
            problems.extend(drifts)
            if not path.exists():
                problems.append(f"{path}: {UNCOMPILED.format(task_dir=task_dir)}")
            elif not drifts and path.read_text(encoding="utf-8") != text:
                print(f"# {path}: semantically identical, formatting differs (normalized on write)")
        else:
            # In write mode, task.yaml is the source of truth; overwrite generated output.
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            print(f"{path}: generated from task.yaml")
    return problems


GENERATED_FILES = ("task.toml", "tests/verifier-config.json", "instruction.md")


def clean_task(task_dir: Path) -> None:
    """Remove compiled outputs from a task directory backed by task.yaml."""
    for rel in GENERATED_FILES:
        path = task_dir / rel
        if path.exists():
            path.unlink()
            print(f"{path}: removed generated artifact (source is task.yaml)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m schemas.build")
    parser.add_argument("task_dirs", nargs="+", type=Path)
    parser.add_argument("--check", action="store_true", help="Compare without writing files")
    parser.add_argument("--clean", action="store_true", help="Delete generated files")
    args = parser.parse_args(argv)

    status = 0
    for task_dir in args.task_dirs:
        if not (task_dir / "task.yaml").is_file():
            # Skipping silently would report success for a typo or for a glob the
            # shell never expanded, i.e. for a check that compiled nothing at all.
            print(f"{task_dir}: no task.yaml, not a task directory", file=sys.stderr)
            status = 1
            continue
        if args.clean:
            clean_task(task_dir)
            continue
        problems = build_task(task_dir, check=args.check)
        for problem in problems:
            print(problem, file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
