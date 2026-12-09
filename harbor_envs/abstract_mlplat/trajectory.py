"""Sync raw agent trajectories first, then project canonical trial-level ATIF via upstream converters.

Remote sources are tracked by native relative paths in ``trajectory-raw/manifest.json``
and can be reconciled offline after log collection. Example:
    trajectory = reconcile_trial_trajectory(Path("trial/agent"), model_name="model")
    await environment.finalize_trajectory_sync(strict=True)
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import logging
import os
import re
import shlex
import subprocess
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from harbor.models.trajectories.final_metrics import FinalMetrics
from harbor.models.trajectories.trajectory import Trajectory
from harbor.utils.trajectory_utils import format_trajectory_json

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from harbor.environments.base import ExecResult
    from harbor.models.trial.paths import TrialPaths

_TRAJECTORY_SYNC_INTERVAL_SEC = 10
_RAW_DIR = "trajectory-raw"
# One whole-file base64 command stops fitting the exec channel payload once an agent log grows
# past a few megabytes, so every transfer is split into bounded, resumable chunks.
_TRANSFER_CHUNK_BYTES = 256 * 1024
_TRANSFER_TIMEOUT_SEC = 60
_BASE64_PATTERN = re.compile(r"[A-Za-z0-9+/=]+")
_HEX_DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}")
_LOGGER = logging.getLogger(__name__)
_USAGE_FIELDS = (
    "total_prompt_tokens",
    "total_completion_tokens",
    "total_cached_tokens",
    "total_cost_usd",
)


def _atomic_write(path: Path, content: bytes) -> None:
    """Atomically write content to path, cleaning temporary files on error."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _source_key(family: str, relative: str) -> str:
    """Build the archive ledger key that identifies one raw source across its origins."""
    return f"{family}:{relative}"


class _RawArchive:
    """Per-trial ledger of raw trajectory sources, archiving conflict copies only on non-append rewrites."""

    def __init__(self, agent_dir: Path, session_id: str | None = None) -> None:
        """Load an existing archive or initialize one with a stable trial session ID."""
        self.root = agent_dir / _RAW_DIR
        self.path = self.root / "manifest.json"
        if self.path.exists():
            self._refresh()
        else:
            self.data = {
                "version": 1,
                "trial_session_id": session_id,
                "sources": {},
                "collection_errors": {},
            }

    def _refresh(self) -> None:
        """Reload the latest manifest before synchronous mutation; callers must not await before save()."""
        if self.path.exists():
            data = json.loads(self.path.read_bytes())
            if data["version"] != 1:
                raise ValueError("Unsupported trajectory raw archive version")
            self.data = data

    def save(self) -> None:
        """Atomically persist manifest.json after raw files are already written."""
        if not self.data["trial_session_id"]:
            raise ValueError("Trajectory archive requires a stable trial session id")
        _atomic_write(
            self.path, json.dumps(self.data, indent=2, sort_keys=True).encode()
        )

    def store(self, family: str, relative: str, raw: bytes, origin: str) -> None:
        """Store raw source bytes and record origin without letting stale mirrors overwrite newer data."""
        relative_path = PurePosixPath(relative)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"Unsafe trajectory source path: {relative}")
        self._refresh()
        key = _source_key(family, relative)
        digest = hashlib.sha256(raw).hexdigest()
        entry = self.data["sources"].get(key)
        path = self.root / family / relative
        if entry is None:
            entry = {
                "family": family,
                "relative_path": relative,
                "raw_path": f"{family}/{relative}",
                "primary_origin": origin,
                "origins": {},
                "issues": [],
            }
        elif entry["origins"].get(origin) == digest:
            return
        elif entry["sha256"] != digest and family in {
            "codex",
            "claude-code",
            "opencode",
        }:
            previous = path.read_bytes()
            if not raw.startswith(previous):
                # A final mirror can lag a live snapshot, whereas shrinking at the same origin is truncation.
                stale_mirror = previous.startswith(raw) and (
                    origin != entry["primary_origin"] or origin.startswith("download:")
                )
                if not stale_mirror:
                    revision = f"revisions/{hashlib.sha256(key.encode()).hexdigest()}/{entry['sha256']}"
                    _atomic_write(self.root / revision, previous)
                    issue = {"kind": "non_append_rewrite", "previous_raw": revision}
                    if issue not in entry["issues"]:
                        entry["issues"].append(issue)
                else:
                    entry["origins"][origin] = digest
                    self.save()
                    return
        if entry.get("sha256") != digest:
            _atomic_write(path, raw)
        entry["sha256"] = digest
        entry["origins"][origin] = digest
        self.data["sources"][key] = entry
        self.save()

    def collection_error(self, key: str, error: Exception | None) -> None:
        """Persist unresolved transport errors until a subsequent sync succeeds."""
        self._refresh()
        errors = self.data["collection_errors"]
        if error is not None:
            errors[key] = f"{type(error).__name__}: {error}"
        elif key in errors:
            del errors[key]
        else:
            return
        self.save()


class TrajectoryCollector(ABC):
    """Declare native trajectory paths and single-file conversion; reconciliation handles multi-session projection."""

    remote_path: str
    family: str

    @property
    def remote_paths(self) -> tuple[str, ...]:
        """Return remote path glob patterns for discovery."""
        return (self.remote_path,)

    def relative_path(self, remote: str) -> str:
        """Map a remote path to its stable archive-relative source identity."""
        return PurePosixPath(remote).name

    @abstractmethod
    def artifacts(self, raw: bytes, session_id: str) -> dict[str, bytes]:
        """Convert raw bytes into compatibility artifacts after raw archiving."""


def _session_bytes_to_atif(
    raw: bytes, agent_factory: Callable[..., Any], native_name: str
) -> dict[str, bytes]:
    """Single-file compatibility helper delegating directly to the upstream converter."""
    with tempfile.TemporaryDirectory() as staging:
        session_dir = Path(staging)
        (session_dir / "session.jsonl").write_bytes(_conversion_jsonl_bytes(raw))
        trajectory = agent_factory(session_dir)._convert_events_to_trajectory(
            session_dir
        )
    artifacts = {native_name: raw}
    if trajectory is not None:
        artifacts["trajectory.json"] = format_trajectory_json(
            trajectory.to_json_dict()
        ).encode()
    return artifacts


class AtifTrajectoryCollector(TrajectoryCollector):
    """Collector for agents that write ATIF directly."""

    family = "atif"

    def __init__(self, remote_path: str = "/logs/agent/trajectory.json") -> None:
        """Configure the remote ATIF path (defaults to Harbor's standard trajectory path)."""
        self.remote_path = remote_path

    def artifacts(self, raw: bytes, session_id: str) -> dict[str, bytes]:
        """Return the direct ATIF bytes under trajectory.json."""
        return {"trajectory.json": raw}


class MiniSweTrajectoryCollector(TrajectoryCollector):
    """Collector for mini-swe-agent native trajectories and upstream ATIF conversion."""

    family = "mini-swe"
    remote_path = "/logs/agent/mini-swe-agent.trajectory.json"

    def artifacts(self, raw: bytes, session_id: str) -> dict[str, bytes]:
        """Preserve raw trajectory and delegate to upstream mini-swe-agent conversion."""
        from harbor.agents.installed.mini_swe_agent import (
            convert_mini_swe_agent_to_atif,
        )

        atif = convert_mini_swe_agent_to_atif(json.loads(raw), session_id)
        return {
            "mini-swe-agent.trajectory.json": raw,
            "trajectory.json": format_trajectory_json(atif.to_json_dict()).encode(),
        }


class CodexTrajectoryCollector(TrajectoryCollector):
    """Collector for Codex live and final rollout JSONL files."""

    family = "codex"
    remote_path = "/tmp/codex-home/sessions/*/*/*/rollout-*.jsonl"
    roots = ("/tmp/codex-home/sessions/", "/logs/agent/sessions/")

    @property
    def remote_paths(self) -> tuple[str, ...]:
        """Discover rollout files across both live home and final session archive roots."""
        return tuple(root + "**/rollout-*.jsonl" for root in self.roots)

    def relative_path(self, remote: str) -> str:
        """Strip live/final root prefixes while preserving date and rollout filename."""
        return next(
            remote.removeprefix(root) for root in self.roots if remote.startswith(root)
        )

    def artifacts(self, raw: bytes, session_id: str) -> dict[str, bytes]:
        """Single-file compatibility converter for Codex rollouts."""
        from harbor.agents.installed.codex import Codex

        return _session_bytes_to_atif(raw, Codex, "codex-session.jsonl")


class ClaudeCodeTrajectoryCollector(TrajectoryCollector):
    """Collector for Claude Code main and subagent JSONL transcripts."""

    family = "claude-code"
    root = "/logs/agent/sessions/projects/"
    remote_path = root + "*/*.jsonl"

    @property
    def remote_paths(self) -> tuple[str, ...]:
        """Discover all project transcripts and subagents for whole-directory deduplication."""
        return (self.root + "**/*.jsonl",)

    def relative_path(self, remote: str) -> str:
        """Preserve project/session/subagent relative path under the projects root."""
        return remote.removeprefix(self.root)

    def artifacts(self, raw: bytes, session_id: str) -> dict[str, bytes]:
        """Single-file compatibility converter; reconcile runs full-directory deduplication."""
        from harbor.agents.installed.claude_code import ClaudeCode

        return _session_bytes_to_atif(raw, ClaudeCode, "claude-code-session.jsonl")


class OpenCodeTrajectoryCollector(TrajectoryCollector):
    """Collector for OpenCode completed-step conversion and opencode.txt output."""

    family = "opencode"
    remote_path = "/logs/agent/opencode.txt"

    def artifacts(self, raw: bytes, session_id: str) -> dict[str, bytes]:
        """Tolerate banners and partial trailing lines while converting completed steps."""
        from harbor.agents.installed.opencode import OpenCode

        events, _ = _jsonl_events(raw, allow_banner=True)
        converter = OpenCode(logs_dir=Path(tempfile.gettempdir()))
        trajectory = converter._convert_events_to_trajectory(events)
        artifacts = {"opencode.txt": raw}
        if trajectory is not None:
            artifacts["trajectory.json"] = format_trajectory_json(
                trajectory.to_json_dict()
            ).encode()
        return artifacts


def _conversion_jsonl_bytes(raw: bytes) -> bytes:
    """Trim only an incomplete trailing UTF-8 sequence at EOF for conversion while keeping raw intact."""
    try:
        raw.decode()
    except UnicodeDecodeError as exc:
        if exc.reason != "unexpected end of data" or exc.end != len(raw):
            raise
        return raw[: raw.rfind(b"\n") + 1]
    return raw


def _jsonl_events(
    raw: bytes, *, allow_banner: bool = False
) -> tuple[list[dict], list[str]]:
    """Parse raw JSONL for identity and diagnostics without dropping prior events or inventing data."""
    converted = _conversion_jsonl_bytes(raw)
    events, issues = [], [] if converted == raw else ["partial_jsonl_tail:utf8"]
    lines = converted.decode().splitlines()
    for index, line in enumerate(lines, 1):
        if not line.strip() or (allow_banner and not line.lstrip().startswith("{")):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            partial = index == len(lines) and line.lstrip().startswith("{")
            issues.append(
                f"{'partial_jsonl_tail' if partial else 'malformed_jsonl'}:{index}"
            )
            continue
        if not isinstance(event, dict):
            issues.append(f"non_object_jsonl:{index}")
            continue
        events.append(event)
    return events, issues


def _ingest_downloaded_sources(archive: _RawArchive, agent_dir: Path) -> None:
    """Ingest native logs downloaded by Harbor offline without treating derived ATIF as new history."""
    collectors = (CodexTrajectoryCollector(), ClaudeCodeTrajectoryCollector())
    for collector in collectors:
        root = agent_dir / "sessions"
        pattern = "**/rollout-*.jsonl"
        if isinstance(collector, ClaudeCodeTrajectoryCollector):
            root /= "projects"
            pattern = "**/*.jsonl"
        for path in sorted(root.glob(pattern)):
            relative = path.relative_to(root).as_posix()
            archive.store(
                collector.family, relative, path.read_bytes(), f"download:{relative}"
            )
    for collector in (OpenCodeTrajectoryCollector(), MiniSweTrajectoryCollector()):
        path = agent_dir / PurePosixPath(collector.remote_path).name
        if path.is_file():
            archive.store(
                collector.family, path.name, path.read_bytes(), f"download:{path.name}"
            )
    # Preserve real instructions recorded by upstream post-convert for older OpenCode streams.
    previous = agent_dir / "trajectory.json"
    if previous.is_file() and any(
        entry["family"] == "opencode" for entry in archive.data["sources"].values()
    ):
        data = json.loads(previous.read_bytes())
        if data.get("agent", {}).get(
            "name"
        ) == "opencode" and "collection_incomplete" not in (data.get("extra") or {}):
            archive.store(
                "atif", previous.name, previous.read_bytes(), "upstream-post-convert"
            )


def _codex_metrics(trajectory: Trajectory, events: list[dict]) -> None:
    """Preserve native 0 vs unknown usage semantics without double-counting cached input tokens."""
    for event in reversed(events):
        payload = event.get("payload", {})
        if event.get("type") != "event_msg" or payload.get("type") != "token_count":
            continue
        info = payload.get("info")
        if not isinstance(info, dict) or not isinstance(
            info.get("total_token_usage"), dict
        ):
            continue
        usage = info["total_token_usage"]
        metrics = trajectory.final_metrics or FinalMetrics()
        for field, key in zip(
            _USAGE_FIELDS[:3], ("input_tokens", "output_tokens", "cached_input_tokens")
        ):
            setattr(metrics, field, usage.get(key))
        trajectory.final_metrics = metrics
        return


def _source_events(
    key: str,
    raw: bytes,
    issues: list[dict],
    pending: list[dict],
    *,
    allow_banner: bool = False,
) -> list[dict]:
    """Record parse errors separately from benign partial trailing lines."""
    events, diagnostics = _jsonl_events(raw, allow_banner=allow_banner)
    if any(diagnostic.startswith("non_object_jsonl:") for diagnostic in diagnostics):
        raise ValueError("Native JSONL contains a non-object event")
    for diagnostic in diagnostics:
        target = pending if diagnostic.startswith("partial_jsonl_tail:") else issues
        target.append({"source": key, "kind": diagnostic})
    return events


def _convert_codex(
    sources: list[tuple[str, dict, bytes]],
    model_name: str | None,
    issues: list[dict],
    pending: list[dict],
) -> list[tuple[Trajectory, list[str], list[str]]]:
    """Merge prefix snapshots by session ID and invoke the upstream converter once per session."""
    from harbor.agents.installed.codex import Codex

    sessions: dict[str, list[tuple[str, bytes, list[dict]]]] = {}
    for key, _, raw in sources:
        try:
            events = _source_events(key, raw, issues, pending)
            if not events:
                pending.append({"source": key, "kind": "no_events_yet"})
                continue
            metas = [
                event.get("payload", {})
                for event in events
                if event.get("type") == "session_meta"
            ]
            ids = {meta.get("id") or meta.get("session_id") for meta in metas}
            ids.discard(None)
            if len(ids) != 1 or not all(isinstance(sid, str) and sid for sid in ids):
                raise ValueError("Missing or ambiguous native session id")
            sid = next(iter(ids))
            if any(
                meta.get(name)
                for meta in metas
                for name in ("forked_from_id", "forked_from", "parent_session_id")
            ):
                issues.append({"source": key, "kind": "unsupported_copied_history"})
            sessions.setdefault(sid, []).append((key, raw, events))
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            issues.append(
                {
                    "source": key,
                    "kind": "invalid_native_source",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    converted = []
    event_owners: dict[tuple[str, str], str] = {}
    for sid, snapshots in sorted(sessions.items()):
        snapshots.sort(key=lambda item: (-len(item[1]), item[0]))
        key, raw, events = snapshots[0]
        keys = sorted(item[0] for item in snapshots)
        if any(not raw.startswith(item[1]) for item in snapshots):
            issues.append(
                {
                    "session_id": sid,
                    "sources": keys,
                    "kind": "unsupported_divergent_session_snapshots",
                }
            )
        try:
            # Detect copied history only via opaque native event/call IDs, never text similarity.
            previous_usage: dict[str, int] = {}
            for event in events:
                payload = event.get("payload", {})
                if (
                    event.get("type") == "event_msg"
                    and payload.get("type") == "token_count"
                ):
                    usage = (payload.get("info") or {}).get("total_token_usage") or {}
                    for name in (
                        "input_tokens",
                        "output_tokens",
                        "cached_input_tokens",
                    ):
                        value = usage.get(name)
                        if value is not None:
                            if value < previous_usage.get(name, 0):
                                issues.append(
                                    {
                                        "sources": keys,
                                        "kind": "unsupported_usage_reset",
                                        "field": name,
                                    }
                                )
                            previous_usage[name] = value
                if event.get("type") != "response_item":
                    continue
                for name in ("id", "call_id"):
                    identity = payload.get(name)
                    if not identity:
                        continue
                    token = (name, identity)
                    owner = event_owners.setdefault(token, sid)
                    if owner != sid:
                        issue = {
                            "kind": "unsupported_copied_history",
                            "session_ids": sorted([owner, sid]),
                        }
                        if issue not in issues:
                            issues.append(issue)
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "session.jsonl").write_bytes(_conversion_jsonl_bytes(raw))
                trajectory = Codex(
                    root, model_name=model_name
                )._convert_events_to_trajectory(root)
            if trajectory is None:
                # Upstream Codex emits steps only for messages or paired tool outputs.
                completed = any(
                    event.get("type") == "response_item"
                    and event.get("payload", {}).get("type")
                    in {
                        "message",
                        "function_call_output",
                        "custom_tool_call_output",
                        "web_search_call",
                    }
                    for event in events
                )
                if completed:
                    raise ValueError("Completed native history produced no steps")
                pending.append(
                    {"sources": keys, "session_id": sid, "kind": "no_steps_yet"}
                )
                continue
            _codex_metrics(trajectory, events)
            meta_event = next(
                event for event in events if event.get("type") == "session_meta"
            )
            trajectory.extra = {
                **(trajectory.extra or {}),
                "native_session_created_at": meta_event["payload"].get("timestamp")
                or meta_event.get("timestamp"),
            }
            converted.append((trajectory, keys, [sid]))
        except Exception as exc:  # noqa: BLE001 - isolate single-session converter failure
            issues.append(
                {
                    "sources": keys,
                    "kind": "conversion_error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return converted


def _convert_claude(
    sources: list[tuple[str, dict, bytes]],
    agent_dir: Path,
    model_name: str | None,
    issues: list[dict],
    pending: list[dict],
) -> list[tuple[Trajectory, list[str], list[str]]]:
    """Convert all Claude Code files in one whole-directory pass reusing upstream deduplication."""
    from harbor.agents.installed.claude_code import ClaudeCode

    class ArchiveClaudeCode(ClaudeCode):
        """Preserve unknown usage semantics instead of filling missing values with zero."""

        @staticmethod
        def _build_metrics(usage: Any) -> Any:
            """Delegate to upstream metrics while keeping omitted fields as None."""
            metrics = ClaudeCode._build_metrics(usage)
            if metrics is not None:
                if any(
                    usage.get(key) is None
                    for key in (
                        "input_tokens",
                        "cache_read_input_tokens",
                        "cache_creation_input_tokens",
                    )
                ):
                    metrics.prompt_tokens = None
                metrics.completion_tokens = usage.get("output_tokens")
                metrics.cached_tokens = usage.get("cache_read_input_tokens")
            return metrics

    session_ids: set[str] = set()
    event_uuids: dict[str, dict] = {}
    has_messages = False
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for key, entry, raw in sources:
            try:
                events = _source_events(key, raw, issues, pending)
                session_ids.update(
                    event["sessionId"] for event in events if event.get("sessionId")
                )
                has_messages |= any(
                    event.get("type") in {"user", "assistant"} and event.get("message")
                    for event in events
                )
                for event in events:
                    uuid = event.get("uuid")
                    if uuid and event_uuids.setdefault(uuid, event) != event:
                        issues.append(
                            {
                                "source": key,
                                "kind": "conflicting_event_uuid",
                                "uuid": uuid,
                            }
                        )
                # Stage main files flat while keeping subagents nested for upstream whole-directory scan.
                name = hashlib.sha256(key.encode()).hexdigest() + ".jsonl"
                path = (
                    root
                    / (
                        "subagents"
                        if "subagents" in PurePosixPath(entry["relative_path"]).parts
                        else ""
                    )
                    / name
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(_conversion_jsonl_bytes(raw))
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                issues.append(
                    {
                        "source": key,
                        "kind": "invalid_native_source",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        converter = ArchiveClaudeCode(agent_dir, model_name=model_name)
        trajectory = converter._convert_events_to_trajectory(root)
    if trajectory is None:
        if has_messages:
            raise ValueError("Completed Claude history produced no steps")
        pending.append({"family": "claude-code", "kind": "no_steps_yet"})
        return []
    # Whole-directory deduplication is already complete; propagate unknown usage fields only.
    agent_steps = [step for step in trajectory.steps if step.source == "agent"]
    metrics = trajectory.final_metrics
    if metrics is not None:
        for total, field in zip(
            _USAGE_FIELDS[:3], ("prompt_tokens", "completion_tokens", "cached_tokens")
        ):
            if any(getattr(step.metrics, field, None) is None for step in agent_steps):
                setattr(metrics, total, None)
        estimated = (metrics.extra or {}).get("cost_source") == "litellm_estimate"
        if (
            estimated
            and any(getattr(metrics, field) is None for field in _USAGE_FIELDS[:3])
        ) or (not estimated and len(session_ids) > 1):
            metrics.total_cost_usd = None
    return [(trajectory, sorted(key for key, _, _ in sources), sorted(session_ids))]


def _convert_opencode(
    raw: bytes,
    agent_dir: Path,
    model_name: str | None,
) -> Trajectory | None:
    """Reuse completed-step conversion while preserving real instructions recorded upstream."""
    from harbor.agents.installed.opencode import OpenCode

    converter = OpenCode(agent_dir, model_name=model_name)
    previous = agent_dir / _RAW_DIR / "atif/trajectory.json"
    if previous.is_file():
        data = json.loads(previous.read_bytes())
        if data.get("agent", {}).get("name") == "opencode":
            converter._instruction = next(
                (
                    step["message"]
                    for step in data.get("steps", [])
                    if step.get("source") == "user"
                    and isinstance(step.get("message"), str)
                ),
                None,
            )
    events, _ = _jsonl_events(raw, allow_banner=True)
    trajectory = converter._convert_events_to_trajectory(events)
    if trajectory is None:
        return None
    if converter._instruction and not any(
        event.get("type") == "user" for event in events
    ):
        trajectory.steps[0].extra = {
            "input_provenance": {
                "source_key": "atif:trajectory.json",
                "kind": "upstream_recorded_instruction",
            }
        }
    # Check whether upstream aggregation replaced missing usage fields with zero.
    finishes = []
    in_step = False
    for event in events:
        if event.get("type") == "step_start":
            in_step = True
        elif event.get("type") == "step_finish" and in_step:
            finishes.append(event.get("part", {}))
            in_step = False
    known: dict[str, list[Any]] = {field: [] for field in _USAGE_FIELDS}
    for step, finish in zip(
        (step for step in trajectory.steps if step.source == "agent"),
        finishes,
        strict=True,
    ):
        tokens = finish.get("tokens", {})
        cache = tokens.get("cache", {})
        prompt = tokens.get("input")
        cached = cache.get("read")
        values = [
            None if prompt is None or cached is None else prompt + cached,
            tokens.get("output"),
            cached,
            finish.get("cost"),
        ]
        for field, value in zip(_USAGE_FIELDS, values):
            known[field].append(value)
        if step.metrics is not None:
            for field, value in zip(
                ("prompt_tokens", "completion_tokens", "cached_tokens", "cost_usd"),
                values,
            ):
                setattr(step.metrics, field, value)
    for field, values in known.items():
        if any(value is None for value in values):
            setattr(trajectory.final_metrics, field, None)
        elif all(value == 0 for value in values):
            setattr(trajectory.final_metrics, field, 0)
    return trajectory


def _flatten_trajectories(
    contributions: list[tuple[Trajectory, list[str], list[str]]],
    trial_id: str,
    issues: list[dict],
    pending: list[dict],
) -> Trajectory:
    """Flatten steps across contributions in native creation order with scope-level provenance."""
    contributions.sort(
        key=lambda item: (
            (item[0].extra or {}).get("native_session_created_at")
            or item[0].steps[0].timestamp
            or "",
            item[2],
            item[1],
        )
    )
    steps, ranges = [], []
    for trajectory, sources, session_ids in contributions:
        start = len(steps) + 1
        provenance = {
            "native_session_ids": session_ids,
            "source_keys": sources,
            "scope": "upstream_conversion_group",
        }
        for original in trajectory.steps:
            step = original.model_copy(deep=True)
            step.step_id = len(steps) + 1
            step.extra = {
                **(step.extra or {}),
                "trajectory_provenance": {
                    **provenance,
                    "native_step_id": original.step_id,
                },
            }
            steps.append(step)
        ranges.append(
            {
                **provenance,
                "step_range": [start, len(steps)],
                "native_final_metrics": trajectory.final_metrics.model_dump(mode="json")
                if trajectory.final_metrics
                else None,
            }
        )
    # Sum per-contribution final metrics; any unknown contribution marks that total unknown.
    totals: dict[str, Any] = {}
    for field in _USAGE_FIELDS:
        values = [getattr(item[0].final_metrics, field, None) for item in contributions]
        totals[field] = (
            sum(values)
            if not issues and not pending and all(value is not None for value in values)
            else None
        )
    result = contributions[0][0].model_copy(deep=True)
    result.session_id = trial_id
    result.steps = steps
    result.final_metrics = FinalMetrics(**totals, total_steps=len(steps))
    result.extra = {
        **(result.extra or {}),
        "collection_incomplete": bool(issues),
        "collection_issues": issues,
        "collection_pending": pending,
        "trajectory_contributions": ranges,
    }
    return Trajectory.model_validate(result.model_dump(mode="json"))


def reconcile_trial_trajectory(
    agent_dir: Path,
    *,
    model_name: str | None = None,
) -> Trajectory | None:
    """Reconcile canonical trial-level ATIF offline from archived raw sources and downloaded logs."""
    archive = _RawArchive(agent_dir)
    if not archive.path.exists():
        return None
    _ingest_downloaded_sources(archive, agent_dir)
    issues = [
        {"source": key, "kind": "collection_error", "error": value}
        for key, value in sorted(archive.data["collection_errors"].items())
    ]
    families: dict[str, list[tuple[str, dict, bytes]]] = {}
    for key, entry in sorted(archive.data["sources"].items()):
        raw = (archive.root / entry["raw_path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError(f"Trajectory raw archive hash mismatch: {key}")
        families.setdefault(entry["family"], []).append((key, entry, raw))
        issues.extend({"source": key, **issue} for issue in entry["issues"])
    contributions = []
    pending: list[dict] = []
    for family, sources in families.items():
        # Skip derived ATIF snapshots when native raw sources are present.
        if family == "atif" and len(families) > 1:
            continue
        try:
            if family == "codex":
                contributions.extend(
                    _convert_codex(sources, model_name, issues, pending)
                )
            elif family == "claude-code":
                contributions.extend(
                    _convert_claude(sources, agent_dir, model_name, issues, pending)
                )
            else:
                for key, _, raw in sources:
                    if family == "opencode":
                        events = _source_events(
                            key, raw, issues, pending, allow_banner=True
                        )
                        trajectory = _convert_opencode(raw, agent_dir, model_name)
                        if trajectory is None and not any(
                            event.get("type") == "step_finish" for event in events
                        ):
                            pending.append({"source": key, "kind": "no_steps_yet"})
                            continue
                    else:
                        collector = {
                            "mini-swe": MiniSweTrajectoryCollector,
                            "atif": AtifTrajectoryCollector,
                        }[family]()
                        artifacts = collector.artifacts(
                            raw, archive.data["trial_session_id"]
                        )
                        trajectory = Trajectory.model_validate_json(
                            artifacts["trajectory.json"]
                        )
                    if trajectory is None:
                        raise ValueError(f"Completed history produced no steps: {key}")
                    contributions.append(
                        (
                            trajectory,
                            [key],
                            [trajectory.session_id] if trajectory.session_id else [],
                        )
                    )
        except Exception as exc:  # noqa: BLE001 - preserve other families and record the issue
            issues.append(
                {
                    "family": family,
                    "kind": "conversion_error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    archive.data["projection_issues"] = issues
    archive.data["pending_sources"] = pending
    archive.save()
    if not contributions:
        (agent_dir / "trajectory.json").unlink(missing_ok=True)
        if issues:
            raise ValueError(
                f"No convertible trajectory in managed raw archive: {issues}"
            )
        return None
    trajectory = _flatten_trajectories(
        contributions, archive.data["trial_session_id"], issues, pending
    )
    _atomic_write(
        agent_dir / "trajectory.json",
        format_trajectory_json(trajectory.to_json_dict()).encode(),
    )
    if issues:
        _LOGGER.warning("Incomplete trajectory projection: %s", issues)
    return trajectory


def _remote_status_command(remote: str) -> str:
    """Build a command reporting a remote file's byte length and the SHA-256 of exactly those bytes.

    Hashing the measured prefix instead of the whole file keeps the signature comparable with a
    transfer bounded by the same length while the agent keeps appending to the log.
    """
    quoted = shlex.quote(remote)
    return (
        f'size=$(wc -c < {quoted}) && printf "%s\\n" "$size" && '
        f'head -c "$size" {quoted} | sha256sum'
    )


def _parse_remote_status(remote: str, stdout: str) -> tuple[str, int]:
    """Parse ``(sha256, size)`` from a status response without being confused by transport noise."""
    digest, size = "", -1
    for line in stdout.splitlines():
        fields = line.split()
        if len(fields) == 1 and fields[0].isdigit():
            size = int(fields[0])
        elif len(fields) == 2 and _HEX_DIGEST_PATTERN.fullmatch(fields[0]):
            digest = fields[0]
    if not digest or size < 0:
        raise RuntimeError(f"Invalid trajectory status response for {remote}")
    return digest, size


def _chunk_transfer_command(remote: str, index: int) -> str:
    """Build a command emitting base64 for a single bounded chunk of a remote file."""
    return (
        f"dd if={shlex.quote(remote)} bs={_TRANSFER_CHUNK_BYTES} skip={index} "
        "count=1 2>/dev/null | base64 -w0"
    )


def _decode_chunk(remote: str, index: int, stdout: str) -> bytes:
    """Decode one chunk payload, tolerating channel banners and the trailing transport newline."""
    payloads = [
        stripped
        for line in stdout.splitlines()
        if (stripped := line.strip()) and _BASE64_PATTERN.fullmatch(stripped)
    ]
    if not payloads:
        raise RuntimeError(
            f"Trajectory transfer returned no payload for {remote} chunk {index}"
        )
    return base64.b64decode(max(payloads, key=len), validate=True)


def _archived_origin_bytes(archive: _RawArchive, key: str, origin: str) -> bytes:
    """Return the bytes *origin* last contributed to *key*, which an append-only log extends."""
    entry = archive.data["sources"].get(key)
    if entry is None or entry["origins"].get(origin) != entry.get("sha256"):
        return b""
    raw = (archive.root / entry["raw_path"]).read_bytes()
    return raw if hashlib.sha256(raw).hexdigest() == entry["sha256"] else b""


class TrajectorySyncMixin:
    """Multi-source trajectory syncing over exec-only environments with a strict final barrier."""

    if TYPE_CHECKING:
        logger: logging.Logger
        session_id: str
        trial_paths: TrialPaths
        _trajectory_sync_task: asyncio.Task[None] | None
        _trajectory_remote_signatures: dict[str, str]
        _trajectory_partial_reads: dict[str, bytes]
        _exec_cmd_platform: Callable[..., Awaitable[ExecResult]]

    def _trajectory_collectors(self) -> Sequence[TrajectoryCollector]:
        """Declare supported native trajectory collectors."""
        return (
            MiniSweTrajectoryCollector(),
            OpenCodeTrajectoryCollector(),
            CodexTrajectoryCollector(),
            ClaudeCodeTrajectoryCollector(),
            AtifTrajectoryCollector(),
        )

    async def _resolve_remote_paths(self, pattern: str) -> list[str]:
        """Expand all matching remote glob paths using NUL delimiters."""
        if "/**/" in pattern:
            root, name = pattern.split("/**/", 1)
            command = (
                f"if [ -d {shlex.quote(root)} ]; then find {shlex.quote(root)} "
                f"-type f -name {shlex.quote(name)} -print0; fi"
            )
        else:
            command = f'for f in {pattern}; do if [ -f "$f" ]; then printf "%s\\0" "$f"; fi; done'
        result = await self._exec_cmd_platform(command, timeout_sec=30)
        if result.return_code != 0:
            raise RuntimeError(
                f"Trajectory discovery failed for {pattern}: {result.stderr}"
            )
        # Strip only the single trailing transport newline without altering embedded whitespace.
        payload = (result.stdout or "").removesuffix("\n")
        if payload in {"", "\0"}:
            return []
        if not payload.endswith("\0"):
            raise RuntimeError(
                f"Invalid NUL trajectory discovery response for {pattern}"
            )
        paths = payload[:-1].split("\0")
        if any(not path.startswith("/") for path in paths):
            raise RuntimeError(
                f"Invalid absolute trajectory source in response for {pattern}"
            )
        return sorted(paths)

    async def _remote_file_status(self, remote: str) -> tuple[str, int]:
        """Measure a remote source: the SHA-256 and byte length of the prefix a transfer reproduces."""
        result = await self._exec_cmd_platform(
            _remote_status_command(remote), timeout_sec=30
        )
        if result.return_code != 0:
            raise RuntimeError(
                f"Trajectory signature failed for {remote}: {result.stderr}"
            )
        return _parse_remote_status(remote, result.stdout or "")

    async def _read_remote_file(
        self, remote: str, size: int, prefix: bytes = b""
    ) -> bytes:
        """Reassemble the first *size* bytes of a remote file in bounded chunks, reusing *prefix*.

        Reading resumes on a chunk boundary, so an append-only log costs one request per chunk it
        grew into. A partial read is cached per remote path, which keeps a failed chunk from
        restarting a multi-megabyte transfer at the first chunk on the next poll.
        """
        if not hasattr(self, "_trajectory_partial_reads"):
            self._trajectory_partial_reads = {}
        total = (size + _TRANSFER_CHUNK_BYTES - 1) // _TRANSFER_CHUNK_BYTES
        start = min(len(prefix), size) // _TRANSFER_CHUNK_BYTES
        data = bytearray(prefix[: start * _TRANSFER_CHUNK_BYTES])
        if total - start > 1:
            self.logger.info(
                "Transferring trajectory source %s: chunks %d-%d of %d bytes",
                remote,
                start,
                total - 1,
                size,
            )
        try:
            for index in range(start, total):
                result = await self._exec_cmd_platform(
                    _chunk_transfer_command(remote, index),
                    timeout_sec=_TRANSFER_TIMEOUT_SEC,
                )
                if result.return_code != 0:
                    raise RuntimeError(
                        f"Trajectory transfer failed for {remote} chunk {index}: {result.stderr}"
                    )
                data += _decode_chunk(remote, index, result.stdout or "")
        except BaseException:
            # Keep the verified prefix so the next poll resumes instead of re-reading from zero.
            self._trajectory_partial_reads[remote] = bytes(data)
            raise
        self._trajectory_partial_reads.pop(remote, None)
        # A log that grew during the read can overshoot the measured length; keep the prefix.
        return bytes(data[:size])

    async def _sync_collector_once(
        self, collector: TrajectoryCollector
    ) -> list[Exception]:
        """Compare remote signatures and archive each source atomically without one error blocking others."""
        archive = _RawArchive(self.trial_paths.agent_dir, self.session_id)
        errors = []
        for pattern in collector.remote_paths:
            try:
                remotes = await self._resolve_remote_paths(pattern)
                archive.collection_error(pattern, None)
            except (
                OSError,
                RuntimeError,
                ValueError,
                subprocess.SubprocessError,
            ) as exc:
                errors.append(exc)
                archive.collection_error(pattern, exc)
                continue
            for remote in remotes:
                try:
                    signature, size = await self._remote_file_status(remote)
                    # Cache signatures by concrete remote path; archive normalizes live/final identity.
                    if signature == self._trajectory_remote_signatures.get(remote):
                        archive.collection_error(remote, None)
                        continue
                    key = _source_key(
                        collector.family, collector.relative_path(remote)
                    )
                    prefix = getattr(self, "_trajectory_partial_reads", {}).get(
                        remote
                    ) or _archived_origin_bytes(archive, key, remote)
                    raw = await self._read_remote_file(remote, size, prefix)
                    digest = hashlib.sha256(raw).hexdigest()
                    if digest != signature and prefix:
                        # The source was rewritten rather than appended: ignore the reused prefix.
                        raw = await self._read_remote_file(remote, size)
                        digest = hashlib.sha256(raw).hexdigest()
                    if digest != signature:
                        # Re-measure once to accept a read that matches the current remote state.
                        current: tuple[str, int] | None = None
                        with contextlib.suppress(RuntimeError):
                            current = await self._remote_file_status(remote)
                        if current != (digest, len(raw)):
                            retained = f"unstable/{hashlib.sha256(remote.encode()).hexdigest()}/{digest}"
                            _atomic_write(archive.root / retained, raw)
                            raise RuntimeError(
                                f"Unstable trajectory transfer: {remote}; raw retained at {retained}"
                            )
                    archive.store(
                        collector.family, collector.relative_path(remote), raw, remote
                    )
                    if collector.family in {"opencode", "mini-swe"}:
                        _atomic_write(
                            self.trial_paths.agent_dir / PurePosixPath(remote).name, raw
                        )
                    self._trajectory_remote_signatures[remote] = digest
                    archive.collection_error(remote, None)
                except (
                    OSError,
                    RuntimeError,
                    ValueError,
                    subprocess.SubprocessError,
                ) as exc:
                    errors.append(exc)
                    archive.collection_error(remote, exc)
        return errors

    async def _sync_trajectory_once(self, *, strict: bool = False) -> None:
        """Archive all sources then project canonical ATIF; strict mode raises unresolved errors."""
        # Verifier environments share the trial directory but must not touch the agent archive.
        if not getattr(self, '_collect_agent_trajectory', True):
            return
        errors = []
        before = dict(self._trajectory_remote_signatures)
        for collector in self._trajectory_collectors():
            try:
                errors.extend(await self._sync_collector_once(collector))
            except Exception as exc:  # noqa: BLE001 - collect remaining sources before strict check
                errors.append(exc)
        if (
            not strict
            and not errors
            and before == self._trajectory_remote_signatures
            and not getattr(self, "_trajectory_projection_needed", True)
        ):
            return
        try:
            trajectory = reconcile_trial_trajectory(self.trial_paths.agent_dir)
            if trajectory is not None and (trajectory.extra or {}).get(
                "collection_incomplete"
            ):
                errors.append(
                    ValueError(
                        f"Incomplete trajectory projection: {trajectory.extra['collection_issues']}"
                    )
                )
        except Exception as exc:  # noqa: BLE001 - record live issues and fail under strict mode
            errors.append(exc)
        self._trajectory_projection_needed = bool(errors)
        if errors:
            if strict:
                raise errors[0]
            self.logger.warning("trajectory collection incomplete: %s", errors)

    async def _sync_trajectory_loop(self) -> None:
        """Best-effort background polling while the environment is active."""
        while True:
            try:
                await self._sync_trajectory_once()
            except Exception:
                self.logger.exception("trajectory sync failed")
            await asyncio.sleep(_TRAJECTORY_SYNC_INTERVAL_SEC)

    async def _stop_trajectory_sync(self) -> None:
        """Cancel and await the background poller before final projection."""
        task = self._trajectory_sync_task
        if task is None:
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception as exc:  # noqa: BLE001 - do not let prior poller errors skip final sync
            self.logger.warning("trajectory sync task ended with error: %s", exc)
        finally:
            if self._trajectory_sync_task is task:
                self._trajectory_sync_task = None

    async def finalize_trajectory_sync(self, *, strict: bool = False) -> None:
        """Stop the poller and perform a final sync; strict mode rejects unresolved archive/conversion errors."""
        if not hasattr(self, "_trajectory_finalization_lock"):
            self._trajectory_finalization_lock = asyncio.Lock()
        async with self._trajectory_finalization_lock:
            await self._stop_trajectory_sync()
            self._trajectory_projection_needed = True  # Always re-project on finalization
            await self._sync_trajectory_once(strict=strict)
