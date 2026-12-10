"""Tolerate a broken-pipe agent exit when the submission artifact is already complete.

Node-based agent CLIs can fail their last stdout write once the log capture pipe is gone, which
makes the agent process exit non-zero after it has finished editing and submitting. Harbor records
that failure as ``NonZeroAgentExitCodeError`` on the trial result; the collect hook and the
verifier still run, but a trial that carries ``exception_info`` is not counted as a pass, so an
otherwise valid submission has to be regraded by hand.

This module downgrades that one failure mode to a warning, and only when every gate holds: the
exception type is the unclassified ``NonZeroAgentExitCodeError`` (every cause Harbor recognizes
raises a subclass), its text matches a broken-pipe signature and no other recognized failure
family, and the submission artifact is present, non-empty, and gzip-framed in the environment.
Authoritative validation of the submission stays with the task's collect hook and the verifier;
the probe here only separates "delivered, then tripped over a closed pipe" from "never delivered".
Every decision is mirrored into the trial's agent context metadata and written to
``<trial>/agent/exit-tolerance.json``, so a reviewer can always see that an exit was tolerated.

Example:
    bash scripts/run/run_task.sh --config configs/harbor-modal.yaml --path tasks/<task> \\
      --agent harbor_envs.agents:ExitTolerantOpenCode --model <provider>/<model>
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from harbor.agents.factory import AgentFactory
from harbor.agents.installed.acp_registry import is_acp_registry_shorthand
from harbor.agents.installed.base import NonZeroAgentExitCodeError
from harbor.agents.installed.opencode import OpenCode
from harbor.models.agent.name import AgentName
from harbor.utils.import_path import import_class

if TYPE_CHECKING:
    from harbor.environments.base import BaseEnvironment
    from harbor.models.agent.context import AgentContext

# The collect hook resolves the submission directory the same way, so a probe that disagreed with
# it would measure a different artifact than the one that gets scored.
SUBMISSION_DIR = "/logs/submission"
LAYER_ARTIFACT = "submit_oci.tar.gz"
OUTPUT_DIR_ENV = "HARBOR_PATCH_OUTPUT_DIR"
RECORD_FILENAME = "exit-tolerance.json"
METADATA_KEY = "agent_exit_tolerance"
# Hex of the gzip member header the OCI layer contract requires.
GZIP_MAGIC = "1f8b"
PROBE_TIMEOUT_SEC = 120
MESSAGE_LIMIT = 2000
# How a run opts into the tolerance, and the reminder the launcher prints when it does not. The
# tolerant subclass is not a default: see strict_opencode_notice for why the choice stays explicit.
TOLERANT_IMPORT_PATH = "harbor_envs.agents:ExitTolerantOpenCode"
STRICT_EXIT_NOTICE = (
    "notice: the selected agent is upstream OpenCode, which fails a trial when the agent CLI "
    "exits non-zero on a broken pipe after it has already delivered its submission layer. "
    f"Rerun with --agent {TOLERANT_IMPORT_PATH} to tolerate exactly that exit; see "
    '"Tolerate a broken-pipe agent exit" in docs/running.md. The strict handling stays the '
    "default so results stay comparable with previously published runs."
)
# Paths are interpolated into a shell command that prints JSON, so they stay quoting-free.
SAFE_PATH = re.compile(r"[A-Za-z0-9_./-]+")
# Recognized failure families. Only a lone "pipe" match is tolerable: every other family names a
# cause that can also cut an agent short, and an unrecognized message is never tolerated.
FAILURE_SIGNATURES: dict[str, tuple[str, ...]] = {
    "pipe": (
        r"\bEPIPE\b",
        r"\bERR_STREAM_DESTROYED\b",
        r"\bERR_STREAM_WRITE_AFTER_END\b",
        r"\bSIGPIPE\b",
        r"broken pipe",
    ),
    "provider": (
        r"rate.?limit",
        r"usage limit",
        r"quota exceeded",
        r"invalid.{0,3}api.{0,3}key",
        r"unauthorized",
        r"authentication failed",
        r"\boverloaded\b",
        r"model not found",
        r"context length",
    ),
    "resource": (
        r"\bENOSPC\b",
        r"no space left",
        r"out of memory",
        r"\bSIGKILL\b",
    ),
    "network": (
        r"\bECONNREFUSED\b",
        r"\bECONNRESET\b",
        r"\bENOTFOUND\b",
        r"\bEHOSTUNREACH\b",
        r"getaddrinfo",
    ),
    "timeout": (
        r"\bETIMEDOUT\b",
        r"timed out",
        r"timeout exceeded",
    ),
}
_COMPILED_SIGNATURES = {
    family: tuple(re.compile(pattern, re.IGNORECASE) for pattern in patterns)
    for family, patterns in FAILURE_SIGNATURES.items()
}


def matched_signatures(message: str) -> tuple[str, ...]:
    """Return the matched text of every recognized failure signature, as ``family:match`` pairs."""
    found: list[str] = []
    for family, patterns in _COMPILED_SIGNATURES.items():
        for compiled in patterns:
            match = compiled.search(message)
            if match is not None and (entry := f"{family}:{match.group(0)}") not in found:
                found.append(entry)
    return tuple(found)


def failure_families(message: str) -> frozenset[str]:
    """Return the failure families a message belongs to, empty when nothing is recognized."""
    return frozenset(
        family
        for family, patterns in _COMPILED_SIGNATURES.items()
        if any(compiled.search(message) for compiled in patterns)
    )


def probe_command(submission_dir: str = SUBMISSION_DIR, layer_artifact: str = LAYER_ARTIFACT) -> str:
    """Build a read-only shell command that prints one JSON record describing the submitted layer.

    Only coreutils are used, because the submission images do not share one Python interpreter
    path. The command honors the same output-directory override as the collect hook.
    """
    if not submission_dir.startswith("/") or not SAFE_PATH.fullmatch(submission_dir):
        raise ValueError(f"submission_dir must be an absolute, quoting-free path: {submission_dir!r}")
    if "/" in layer_artifact or not SAFE_PATH.fullmatch(layer_artifact):
        raise ValueError(f"layer_artifact must be a single, quoting-free name: {layer_artifact!r}")
    return (
        "set -u\n"
        f'DIR="${{{OUTPUT_DIR_ENV}:-{submission_dir}}}"\n'
        f'LAYER="$DIR/{layer_artifact}"\n'
        'if [ -f "$LAYER" ]; then\n'
        '  SIZE=$(wc -c <"$LAYER")\n'
        '  MAGIC=$(dd if="$LAYER" bs=2 count=1 2>/dev/null | od -An -tx1 | tr -d " \\n")\n'
        '  DIGEST=$(sha256sum "$LAYER" | cut -d" " -f1)\n'
        '  printf \'{"path": "%s", "present": true, "size_bytes": %s, "magic": "%s", "sha256": "%s"}\\n\''
        ' "$LAYER" "$SIZE" "$MAGIC" "$DIGEST"\n'
        "else\n"
        '  printf \'{"path": "%s", "present": false}\\n\' "$LAYER"\n'
        "fi\n"
    )


def parse_probe(stdout: str | None) -> dict[str, Any]:
    """Return the probe's JSON record, ignoring shell noise printed around it."""
    for line in reversed((stdout or "").splitlines()):
        candidate = line.strip()
        if not candidate.startswith("{"):
            continue
        try:
            record = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(record, dict) and "present" in record:
            return record
    raise ValueError("submission probe printed no JSON record")


def submission_rejection(record: dict[str, Any]) -> str | None:
    """Return why a probe record does not evidence a complete submission, or None when it does."""
    if "error" in record:
        return str(record["error"])
    if not record.get("present"):
        return f"submission artifact is absent: {record.get('path')}"
    size = record.get("size_bytes")
    if not isinstance(size, int) or size <= 0:
        return f"submission artifact has no measured size: {size!r}"
    if record.get("magic") != GZIP_MAGIC:
        return f"submission artifact is not gzip-framed: {record.get('magic')!r}"
    return None


@dataclass(frozen=True)
class ExitDecision:
    """One recorded ruling on a non-zero agent exit, kept whether or not the exit was tolerated."""

    tolerated: bool
    reason: str
    agent: str
    exception_type: str
    families: tuple[str, ...]
    signatures: tuple[str, ...]
    message: str
    submission: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        """Render the ruling as the JSON object stored in the trial and the agent context."""
        return {
            "tolerated": self.tolerated,
            "reason": self.reason,
            "agent": self.agent,
            "exception_type": self.exception_type,
            "failure_families": list(self.families),
            "matched_signatures": list(self.signatures),
            "submission": self.submission,
            "message": self.message[:MESSAGE_LIMIT],
        }


class ExitToleranceMixin:
    """Treat a broken-pipe agent exit as a warning when the submitted layer is already complete.

    Mix in before an installed Harbor agent class. Accepted keyword arguments, settable per run
    through ``agents[].kwargs``: ``submission_dir``, ``layer_artifact``, and ``tolerate_pipe_exit``
    (set it to false to keep the upstream strict behavior without changing the configured agent).
    """

    def __init__(
        self,
        *args,
        submission_dir: str = SUBMISSION_DIR,
        layer_artifact: str = LAYER_ARTIFACT,
        tolerate_pipe_exit: bool = True,
        **kwargs,
    ):
        """Validate the submission contract eagerly so a bad path fails before the agent runs."""
        super().__init__(*args, **kwargs)
        if type(tolerate_pipe_exit) is not bool:
            raise TypeError("tolerate_pipe_exit must be a boolean")
        self._probe_command = probe_command(submission_dir, layer_artifact)
        self._tolerate_pipe_exit = tolerate_pipe_exit

    async def run(
        self,
        instruction: str,
        environment: "BaseEnvironment",
        context: "AgentContext",
    ) -> None:
        """Run the wrapped agent, recording and possibly tolerating a non-zero exit code."""
        try:
            await super().run(instruction=instruction, environment=environment, context=context)
        except NonZeroAgentExitCodeError as exc:
            decision = await self._rule_on_exit(environment, exc)
            self._record_decision(decision, context)
            if not decision.tolerated:
                raise
            self.logger.warning(
                f"Tolerating non-zero agent exit ({decision.exception_type}): {decision.reason}"
            )

    async def _rule_on_exit(
        self,
        environment: "BaseEnvironment",
        exc: NonZeroAgentExitCodeError,
    ) -> ExitDecision:
        """Apply the tolerance gates in cheapest-first order, probing only a candidate failure."""
        message = str(exc)
        families = failure_families(message)

        def ruling(tolerated: bool, reason: str, submission: dict[str, Any] | None = None) -> ExitDecision:
            return ExitDecision(
                tolerated=tolerated,
                reason=reason,
                agent=self.name(),
                exception_type=type(exc).__name__,
                families=tuple(sorted(families)),
                signatures=matched_signatures(message),
                message=message,
                submission=submission,
            )

        if not self._tolerate_pipe_exit:
            return ruling(False, "exit tolerance is disabled for this agent")
        if type(exc) is not NonZeroAgentExitCodeError:
            return ruling(False, f"{type(exc).__name__} names a specific failure cause")
        if "pipe" not in families:
            return ruling(False, "failure text has no broken-pipe signature")
        if families != frozenset({"pipe"}):
            other = ", ".join(sorted(families - {"pipe"}))
            return ruling(False, f"failure text also matches other failure families: {other}")

        submission = await self._probe_submission(environment)
        rejection = submission_rejection(submission)
        if rejection is not None:
            return ruling(False, rejection, submission)
        return ruling(True, "broken-pipe exit with a complete submission artifact", submission)

    async def _probe_submission(self, environment: "BaseEnvironment") -> dict[str, Any]:
        """Measure the submitted layer over the exec channel, reporting problems inside the record.

        Transport failures are returned rather than raised: the agent's own failure must stay the
        exception a strict run reports.
        """
        try:
            result = await environment.exec(
                command=self._probe_command, user="root", timeout_sec=PROBE_TIMEOUT_SEC
            )
        except Exception as exc:
            return {"error": f"submission probe failed: {type(exc).__name__}: {exc}"}
        if result.return_code != 0:
            detail = (result.stderr or result.stdout or "").strip()[:200]
            return {"error": f"submission probe exited {result.return_code}: {detail}"}
        try:
            return parse_probe(result.stdout)
        except ValueError as exc:
            return {"error": str(exc)}

    def _record_decision(self, decision: ExitDecision, context: "AgentContext | None") -> None:
        """Mirror the ruling into the agent context first, then persist it beside the agent logs."""
        payload = decision.as_dict()
        if context is not None:
            metadata = dict(context.metadata or {})
            metadata[METADATA_KEY] = payload
            context.metadata = metadata
        path = Path(self.logs_dir) / RECORD_FILENAME
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        except OSError as exc:
            self.logger.error(f"Failed to write {path}: {exc}")


class ExitTolerantOpenCode(ExitToleranceMixin, OpenCode):
    """OpenCode with broken-pipe exit tolerance.

    ``name()`` stays ``opencode``: the agent, its version, and its prompts are unchanged, and only
    the handling of a non-zero exit differs. A tolerated exit is visible in the trial's
    ``exit-tolerance.json`` and in the agent context metadata of ``result.json``.
    """


def resolve_agent_class(name: str | None, import_path: str | None) -> type | None:
    """Resolve one Harbor agent selection to its class, mirroring the agent factory's precedence.

    Returns None when the selection cannot be resolved locally: an ACP registry shorthand (which
    runs the ACP agent, not an installed one), an unregistered name, or a module that fails to
    import. A genuinely broken selection is reported by Harbor itself, so callers stay quiet.
    """
    # `--agent` is unified upstream, so a name carrying a colon is really an import path.
    if (
        import_path is None
        and name is not None
        and ":" in name
        and not is_acp_registry_shorthand(name)
    ):
        import_path, name = name, None
    if name is not None:
        if is_acp_registry_shorthand(name) or name not in AgentName.values():
            return None
        try:
            return AgentFactory.get_agent_class(AgentName(name))
        except Exception:
            return None
    if import_path is None:
        return None
    try:
        return import_class(import_path, label="agent")
    except Exception:
        return None


def selects_strict_opencode(name: str | None, import_path: str | None) -> bool:
    """Return whether a selection resolves to OpenCode without broken-pipe exit tolerance."""
    agent_class = resolve_agent_class(name, import_path)
    return (
        agent_class is not None
        and issubclass(agent_class, OpenCode)
        and not issubclass(agent_class, ExitToleranceMixin)
    )


def effective_agent_selections(
    config: dict[str, Any],
    agent_name: str | None = None,
    agent_import_path: str | None = None,
) -> tuple[tuple[str | None, str | None], ...]:
    """Return the ``(name, import_path)`` pairs a run will actually use.

    Mirrors ``harbor run``: a command-line agent selection replaces every agent listed in the run
    configuration, and ``--agent`` wins over the deprecated ``--agent-import-path``.
    """
    if agent_name is not None or agent_import_path is not None:
        return ((agent_name, None if agent_name is not None else agent_import_path),)
    return tuple(
        (entry.get("name"), entry.get("import_path"))
        for entry in config.get("agents") or []
        if isinstance(entry, dict)
    )


def strict_opencode_notice(
    config: dict[str, Any],
    agent_name: str | None = None,
    agent_import_path: str | None = None,
) -> str | None:
    """Return a launch-time reminder when a run selects OpenCode without exit tolerance.

    The tolerant subclass is deliberately not a default: tolerating an exit code changes which
    trials count as attempts, and the published OpenCode results were produced with the strict
    upstream handling. A reminder keeps the choice explicit without changing any run's behavior.
    """
    selections = effective_agent_selections(config, agent_name, agent_import_path)
    if any(selects_strict_opencode(name, path) for name, path in selections):
        return STRICT_EXIT_NOTICE
    return None
