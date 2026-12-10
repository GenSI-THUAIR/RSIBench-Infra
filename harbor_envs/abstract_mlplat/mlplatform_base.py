"""Shared capabilities for ML-platform (k8s-like) Harbor environments.

An ML-platform environment is one whose pods are reachable only through a
platform-provided exec channel: no mounted filesystem, no direct SSH
contract, no kubectl. Everything here is implementable on top of a single
primitive -- :meth:`MLPlatformEnvironment._exec_cmd_platform` -- and is therefore
platform-agnostic:

* Chunked base64 file transfer over the exec channel, sized for the most
  restrictive known backend command limits.
* Cluster readiness: block until the accelerator cluster reaches the
  topology the platform job itself declared, via a single-shot Ray probe.
* Workdir locking helpers that stop two concurrent runs from destroying
  each other's trial state.
* Native trajectory synchronization and finalization shared through
  TrajectorySyncMixin, started and stopped by this lifecycle.

Concrete providers may replace the exec-based transfer with a native SDK
(Modal reuses Harbor's upstream implementation) while retaining this lifecycle.

Platform-specific concerns -- job lifecycle, pod naming, transport CLIs,
their quirks and sentinels -- belong in the concrete subclass packages
(:mod:`harbor_envs.modal`).
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import gzip
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import uuid
from enum import Enum
from abc import abstractmethod
from collections.abc import Awaitable, Callable
from pathlib import Path, PurePosixPath
from typing import Any

from harbor.environments.base import BaseEnvironment, ExecResult, OutputStream
from harbor.models.task.config import EnvironmentConfig

from harbor_envs.abstract_mlplat.retry import TransientError, retry_async
from harbor_envs.abstract_mlplat.trajectory import TrajectorySyncMixin


_DOWNLOAD_CLEANUP_TIMEOUT_SEC = 2.0

# Maximum number of *raw* bytes in one base64 upload chunk. The most
# restrictive observed backend (legacy exec transport) executes 2048-byte base64
# payloads but may only echo 4096-byte ones, so keep the encoded payload at
# 2048 bytes.
_UPLOAD_CHUNK_BYTES = 1536
# SSH exec channels can carry larger chunks up to Linux MAX_ARG_STRLEN (128 KiB).
# 64 KiB raw -> ~87 KiB base64; probed once at startup with conservative fallback.
_FAST_UPLOAD_CHUNK_BYTES = int(
    os.environ.get("HARBOR_UPLOAD_FAST_CHUNK_BYTES", str(64 * 1024))
)

# Remote staging area used for base64 upload staging.
_REMOTE_STAGE_DIR = PurePosixPath("/tmp")

# Multi-node jobs may take several minutes for exec readiness; keep HARBOR_MODAL_ prefix for compatibility.
_EXEC_READY_TIMEOUT_SEC = int(
    os.environ.get("HARBOR_MODAL_EXEC_READY_TIMEOUT_SEC", "1800")
)
_EXEC_READY_POLL_INTERVAL_SEC = 10

# Workdir locks older than this threshold are treated as stale and reclaimed.
_WORKDIR_LOCK_STALE_SEC = 6 * 3600

# Multi-node cluster formation timeout after exec readiness (default 4 hours).
_CLUSTER_READY_TIMEOUT_SEC = int(
    os.environ.get("HARBOR_MODAL_CLUSTER_READY_TIMEOUT_SEC", str(4 * 3600))
)
_CLUSTER_READY_POLL_INTERVAL_SEC = 30
_CLUSTER_PROBE_TIMEOUT_SEC = 120
# One-shot Ray cluster topology probe on the head pod emitting a single JSON line.
_CLUSTER_PROBE_SCRIPT = """
for py in python3 /usr/local/python3*/bin/python3; do
  if command -v "$py" >/dev/null 2>&1 && "$py" -c 'import ray' >/dev/null 2>&1; then
    exec "$py" - <<'PROBE_EOF'
import json
import os

import ray

# Prefer Ray's own cluster marker file (properly bracketed for IPv6); fall back to env.
address = ""
for marker in (
    "/tmp/ray/ray_current_cluster",
    "/tmp/ray/ray_current_cluster",
):
    try:
        with open(marker, encoding="utf-8") as stream:
            value = stream.read().strip()
    except OSError:
        continue
    if value:
        address = value
        break
if not address:
    ip = os.environ.get("RAY_IP") or ""
    port = os.environ.get("RAY_SERVE_PORT") or os.environ.get("PORT5") or ""
    if ip and port:
        if ":" in ip and not ip.startswith("["):
            ip = f"[{ip}]"
        address = f"{ip}:{port}"
if not address:
    address = "auto"
try:
    ray.init(
        address=address,
        namespace="harbor-modal-readiness",
        logging_level="ERROR",
    )
    nodes = [node for node in ray.nodes() if node.get("Alive")]
    devices = []
    for node in nodes:
        resources = node.get("Resources") or {}
        devices.append(int(resources.get("NPU") or resources.get("GPU") or 0))
    print(
        json.dumps(
            {
                "nodes_alive": len(nodes),
                "min_devices": min(devices) if devices else 0,
            }
        )
    )
finally:
    ray.shutdown()
PROBE_EOF
  fi
done
echo '{"probe_error": "no python interpreter with ray available"}'
"""


class MLPlatformEnvironment(TrajectorySyncMixin, BaseEnvironment):
    """Base class for exec-channel-only ML platform environments."""

    # Provided by platform subclasses as '<session>:<pid>' for workdir lock ownership.
    _session_tag: str

    def __init__(self, *args, environment_dir, task_env_config, profile_file=None,
                 install_task_skills=False, collect_agent_trajectory=True, **kwargs):
        if type(collect_agent_trajectory) is not bool:
            raise TypeError('collect_agent_trajectory must be a boolean')
        # Apply optional platform profile for this instance without mutating shared task files.
        if profile_file is not None:
            profile_file = (Path(environment_dir) / profile_file).resolve()
            profiles = json.loads(profile_file.read_text())
            task_env_config = EnvironmentConfig.model_validate(profiles[Path(environment_dir).name])
        self._profile_file = profile_file
        self._install_registered_skills = install_task_skills
        self._trajectory_sync_task: asyncio.Task[None] | None = None
        self._trajectory_remote_signatures: dict[str, str] = {}
        super().__init__(*args, environment_dir=environment_dir,
                         task_env_config=task_env_config, **kwargs)
        # Verifier environments share TrialPaths with the agent via <trial>__verifier__<key>
        # and must not collect or overwrite the agent's trajectory archive.
        verifier_prefix = f'{self.trial_paths.trial_dir.name}__verifier__'
        self._collect_agent_trajectory = (
            collect_agent_trajectory and not self.session_id.startswith(verifier_prefix)
        )

    # ------------------------------------------------------------------
    # Platform primitives and hooks
    # ------------------------------------------------------------------

    @property
    def platform_name(self) -> str:
        kind = self.type()
        return kind.value if isinstance(kind, Enum) else kind

    @abstractmethod
    def create_evaluation_environment(self, *, task, trial_paths, logger,
                                      profile=None, mode='score', runtime=None, scoring=None):
        """Construct a separate serving environment from this platform config without starting it."""

    @abstractmethod
    async def service_endpoint(self, port: int) -> str:
        """Return the client-reachable endpoint URL for the given port."""

    async def service_addresses(self, port: int, *, pod_name: str | None = None):
        raise NotImplementedError(f'{self.platform_name} does not expose cluster service addresses')

    async def exec_baseline_probe(self, command: str, *, timeout_sec: int, logger) -> ExecResult:
        return await self.exec(command,cwd='/tmp',timeout_sec=timeout_sec)

    def assert_reference_isolation(self, *, task, benchmark):
        raise NotImplementedError(f'{self.platform_name} does not implement reference mount isolation')

    @abstractmethod
    async def _exec_cmd_platform(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
        pod_name: str | None = None,
        on_output: Callable[[str, OutputStream], Awaitable[None]] | None = None,
    ) -> ExecResult:
        """Run *command* on the platform's target pod and return the result."""

    @abstractmethod
    async def _ensure_job(self) -> None:
        """Create the platform job unless one was supplied externally."""

    @abstractmethod
    async def _stop_owned_job(self) -> None:
        """Stop a job this environment created; never touch external jobs."""

    async def _start_cluster(self) -> None:
        """Trigger cluster startup for jobs that declare one. Default: no-op."""

    async def _on_environment_started(self) -> None:
        """Hook after trial directories are reset, before start() returns."""

    async def _on_environment_stopping(self) -> None:
        """Hook at the beginning of stop(), before any cleanup."""

    async def attach(self) -> None:
        """Open an interactive shell on the job. Optional per platform."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support interactive attach"
        )

    def _expected_cluster_topology(self) -> tuple[int, int]:
        """Return (expected_nodes, min_accelerators_per_node); (0, 0) disables cluster wait."""
        return 0, 0

    def _job_label(self) -> str:
        """Human-readable job label for readiness logs and error messages."""
        return self.environment_name

    def _requires_workdir_lock(self) -> bool:
        """Whether concurrent trials must acquire an exclusive remote workdir lock."""
        return True

    def _should_reset_workdir(self) -> bool:
        """Whether to reset the remote working directory when starting a trial."""
        return True

    # ------------------------------------------------------------------
    # Workdir locking helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _workdir_lock_path(workdir: str) -> str:
        """Return a stable lock path outside workdir unaffected by workdir cleanup."""
        digest = hashlib.sha256(workdir.encode()).hexdigest()[:16]
        return f"/tmp/.harbor-workdir-{digest}.lock"

    @staticmethod
    def _owner_process_is_gone(owner: str) -> bool:
        """Whether a lock owner tag names a launcher process that no longer exists.

        Tags look like ``<session>:<pid>``. Only a definite answer counts as
        abandoned: an unparseable tag, or a pid that still exists, keeps the lock.
        """
        pid_text = owner.strip().rsplit(":", 1)[-1]
        if not pid_text.isdigit():
            return False
        pid = int(pid_text)
        if pid <= 0 or pid == os.getpid():
            return False
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            # Alive, owned by someone else.
            return False
        except OSError:
            return False
        return False

    # ------------------------------------------------------------------
    # Cluster readiness
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_cluster_probe(stdout: str | None) -> dict[str, Any] | None:
        """Return the last valid JSON object line from cluster probe output, or None."""
        for line in reversed((stdout or "").splitlines()):
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                return payload
        return None

    async def _wait_for_cluster_ready(self) -> None:
        """Wait until the multi-node cluster reaches its declared node and accelerator topology."""
        expected_nodes, expected_devices = self._expected_cluster_topology()
        if expected_nodes == 0:
            return
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _CLUSTER_READY_TIMEOUT_SEC
        attempt = 0
        last_detail = "cluster probe produced no output"
        while True:
            attempt += 1
            try:
                result = await self._exec_cmd_platform(
                    _CLUSTER_PROBE_SCRIPT, timeout_sec=_CLUSTER_PROBE_TIMEOUT_SEC
                )
            except subprocess.TimeoutExpired as exc:
                last_detail = f"cluster probe timed out after {exc.timeout}s"
            else:
                probe = self._parse_cluster_probe(result.stdout)
                if probe is None:
                    last_detail = (
                        result.stderr or result.stdout or "no probe output"
                    ).strip()[-500:]
                elif "probe_error" in probe:
                    last_detail = str(probe["probe_error"])[:500]
                else:
                    nodes_alive = int(probe.get("nodes_alive", 0) or 0)
                    min_devices = int(probe.get("min_devices", 0) or 0)
                    if nodes_alive >= expected_nodes and (
                        expected_devices == 0 or min_devices >= expected_devices
                    ):
                        self.logger.info(
                            "Cluster is ready for %s: "
                            "%d/%d nodes alive, %d/%d devices per node",
                            self._job_label(),
                            nodes_alive,
                            expected_nodes,
                            min_devices,
                            expected_devices,
                        )
                        return
                    last_detail = (
                        f"nodes_alive={nodes_alive}/{expected_nodes} "
                        f"min_devices={min_devices}/{expected_devices}"
                    )
            # Abort early if the platform reports a terminal job state.
            if reason := await self._exec_readiness_abort_reason():
                raise RuntimeError(f"{self._job_label()} cluster readiness aborted: {reason}")
            if loop.time() >= deadline:
                raise RuntimeError(
                    f"{self._job_label()} did not reach its declared "
                    f"topology ({expected_nodes} nodes x {expected_devices} "
                    f"devices) within {_CLUSTER_READY_TIMEOUT_SEC}s; "
                    f"last probe: {last_detail}"
                )
            self.logger.info(
                "Waiting for cluster on %s (attempt %d): %s",
                self._job_label(),
                attempt,
                last_detail,
            )
            await asyncio.sleep(_CLUSTER_READY_POLL_INTERVAL_SEC)

    # ------------------------------------------------------------------
    # Exec readiness
    # ------------------------------------------------------------------

    async def _refresh_exec_target(self) -> None:
        """Hook for subclasses to refresh exec target metadata after a failed readiness probe."""
        return None

    async def _exec_readiness_abort_reason(self) -> str | None:
        """Return a platform terminal-state reason, or ``None`` to keep polling."""
        return await self.terminal_state_reason()

    async def terminal_state_reason(self) -> str | None:
        """Return an authoritative terminal job state reason, or None if unavailable."""
        return None

    async def _wait_for_exec(self) -> None:
        """Wait until the remote exec channel becomes ready."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _EXEC_READY_TIMEOUT_SEC
        attempt = 0
        last_error = "exec probe returned no detail"

        while True:
            attempt += 1
            self.logger.info(
                "Checking exec readiness for %s (attempt %d)",
                self._job_label(),
                attempt,
            )
            try:
                result = await self._exec_cmd_platform(
                    "printf mlplatform-exec-ready", timeout_sec=15
                )
            except subprocess.TimeoutExpired as exc:
                last_error = f"exec probe timed out after {exc.timeout}s"
            else:
                if result.return_code == 0 and "mlplatform-exec-ready" in (
                    result.stdout or ""
                ):
                    self.logger.info("Exec channel is ready for %s", self._job_label())
                    return
                detail = (result.stderr or result.stdout or "").strip()
                last_error = detail[-500:] or f"exec probe exited {result.return_code}"

            await self._refresh_exec_target()
            abort_reason = await self._exec_readiness_abort_reason()
            if abort_reason is not None:
                raise RuntimeError(
                    f"Exec channel cannot become ready for {self._job_label()}: "
                    f"{abort_reason}"
                )

            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            delay = min(_EXEC_READY_POLL_INTERVAL_SEC, remaining)
            self.logger.info(
                "Exec channel is not ready for %s; retrying in %.0fs: %s",
                self._job_label(),
                delay,
                last_error,
            )
            await asyncio.sleep(delay)

        raise RuntimeError(
            f"Exec channel did not become ready within {_EXEC_READY_TIMEOUT_SEC}s "
            f"for {self._job_label()}: {last_error}"
        )

    # ------------------------------------------------------------------
    # Workdir locking
    # ------------------------------------------------------------------

    async def _acquire_workdir_lock(self, workdir: str) -> None:
        """Take an exclusive lock on the pod's workdir.

        Two concurrent runs against the same job silently destroy each other:
        start() empties the workdir, so the later run deletes files the
        earlier one is still writing. Failing loudly is far better than
        losing data quietly.
        """
        lock_path = self._workdir_lock_path(workdir)
        probe_script = (
            "set -e\n"
            f"mkdir -p $(dirname {shlex.quote(lock_path)})\n"
            # Remove an abandoned lock so a crashed run cannot block the pod.
            f"if [ -f {shlex.quote(lock_path)} ]; then\n"
            f"  age=$(( $(date +%s) - $(stat -c %Y {shlex.quote(lock_path)}) ))\n"
            f'  [ "$age" -gt {_WORKDIR_LOCK_STALE_SEC} ] '
            f"&& rm -f {shlex.quote(lock_path)}\n"
            "fi\n"
            # noclobber makes this an atomic test-and-set.
            f"set -C; echo {shlex.quote(self._session_tag)} > {shlex.quote(lock_path)} "
            f"&& echo ACQUIRED || cat {shlex.quote(lock_path)}"
        )

        async def _probe() -> str:
            result = await self._exec_cmd_platform(probe_script, timeout_sec=60)
            stdout = (result.stdout or "").strip()
            # Empty stdout with non-zero rc indicates transport flake rather than lock conflict.
            if not stdout and result.return_code != 0:
                raise TransientError(
                    (result.stderr or "")[-300:] or "empty lock probe reply"
                )
            return stdout

        out = await retry_async(
            _probe,
            what=f"probe workdir lock on {self._job_label()}",
            attempts=3,
            delay_sec=10.0,
            backoff=1.0,
            retry_on=(TransientError,),
            logger=self.logger,
        )
        # Treat our own session tag as already acquired if a previous reply was lost.
        # Compare whole lines: a tag ends in the launcher's pid, so a substring
        # test would mistake the owner "<session>:1234" for our own ":123".
        if any(line.strip() == self._session_tag for line in out.splitlines()):
            out = "ACQUIRED"
        if "ACQUIRED" not in out:
            owner = out.splitlines()[-1] if out else "?"
            # The staleness rule above is a backstop, not a recovery path: a run
            # killed mid-flight leaves the lock behind and blocks the pod for
            # hours, which then reads as a broken environment. The owner tag ends
            # in the launcher's pid and the lock can only be taken from a
            # launcher, so when that pid is gone from *this* host the lock is
            # provably abandoned.
            if self._owner_process_is_gone(owner):
                self.logger.warning(
                    "Reclaiming %s from dead owner %s", lock_path, owner
                )
                retry = await self._exec_cmd_platform(
                    f"rm -f {shlex.quote(lock_path)}\n"
                    f"set -C; echo {shlex.quote(self._session_tag)} "
                    f"> {shlex.quote(lock_path)} "
                    f"&& echo ACQUIRED || cat {shlex.quote(lock_path)}",
                    timeout_sec=60,
                )
                out = (retry.stdout or "").strip()
            if "ACQUIRED" not in out:
                raise RuntimeError(
                    f"another run holds {lock_path} (owner: {owner}). "
                    f"Concurrent runs against {self._job_label()} would delete "
                    f"each other's files; wait for it to finish or remove the lock."
                )

    async def _release_workdir_lock(self, workdir: str) -> None:
        """Release the workdir lock, but only if it is still ours."""
        lock_path = self._workdir_lock_path(workdir)
        try:
            # -x anchors the match to a whole line: the tag ends in the launcher's
            # pid, and a substring match would let this run delete the lock of a
            # concurrent launcher whose pid merely extends ours (":123" in ":1234").
            await self._exec_cmd_platform(
                f"if [ -f {shlex.quote(lock_path)} ] && "
                f"grep -qxF {shlex.quote(self._session_tag)} {shlex.quote(lock_path)}; "
                f"then rm -f {shlex.quote(lock_path)}; fi; true",
                timeout_sec=20,
            )
        except (OSError, RuntimeError, subprocess.SubprocessError, TimeoutError) as exc:
            self.logger.debug("best-effort lock release skipped: %s", exc)

    # ------------------------------------------------------------------
    # Task skill injection
    # ------------------------------------------------------------------

    def _task_name(self) -> str:
        """The task this trial runs, derived from Harbor's trial dir naming."""
        trial_name = self.trial_paths.trial_dir.name
        return trial_name.rsplit("__", 1)[0] if "__" in trial_name else ""

    async def _install_task_skills(self) -> None:
        if self._install_registered_skills:
            raise ValueError("Use Harbor's explicit skills configuration; implicit registries are unsupported")

    async def start(self, force_build: bool) -> None:
        """Create or connect to a platform job and prepare work dirs.

        To prevent cross-trial state leakage (a failed agent getting credit
        for a previous trial's artifacts), trial-scoped directories are
        emptied at the start of every trial. Files and processes outside
        those directories are left untouched.
        """
        del force_build  # Platform images are managed externally.
        await self._ensure_job()
        try:
            await self._wait_for_exec()
        except BaseException:
            # _ensure_job may have created a billable job. Exec readiness is
            # still part of start(), so terminal state, timeout, or caller
            # cancellation must roll it back. External jobs are untouched by
            # the platform-specific _stop_owned_job implementation.
            await self._stop_owned_job()
            raise
        await self._start_cluster()
        # Block until the cluster matches the topology the job itself
        # declared. start() returning means the environment is usable;
        # agents must not have to poll for provisioning.
        await self._wait_for_cluster_ready()

        workdir = self.task_env_config.workdir or "/app"
        initial_dirs = [
            "/logs/agent",
            "/logs/verifier",
            "/logs/artifacts",
            "/tests",
            "/solution",
            workdir,
        ]
        # Do not call BaseEnvironment.ensure_dirs here: it dispatches through
        # self.exec(), whose default cwd is the task workdir. A freshly created
        # job does not have that directory yet, so `cd` would fail before
        # mkdir ever runs. _exec_cmd_platform has no implicit cwd and can bootstrap it.
        async def _initialize_dirs() -> None:
            initialized = await self._exec_cmd_platform(
                self._ensure_dirs_command(initial_dirs, chmod=True),
                user="root",
                timeout_sec=60,
            )
            if initialized.return_code != 0:
                raise TransientError(
                    initialized.stderr or initialized.stdout or "empty exec reply"
                )

        # Retry idempotent directory creation briefly right after exec readiness.
        await retry_async(
            _initialize_dirs,
            what=f"initialize Harbor directories on {self._job_label()}",
            attempts=3,
            delay_sec=10.0,
            backoff=1.0,
            retry_on=(TransientError,),
            logger=self.logger,
        )

        if self._requires_workdir_lock():
            await self._acquire_workdir_lock(workdir)

        # Reset trial-scoped directories so a previous trial's artifacts
        # can't cause a false-positive reward. /tests and /solution are
        # re-uploaded by Harbor each trial; /logs/* and the workdir are the
        # agent/verifier working areas.
        reset_dirs = [
            "/logs/agent",
            "/logs/verifier",
            "/logs/artifacts",
            "/tests",
            "/solution",
        ]
        if self._should_reset_workdir():
            reset_dirs.append(workdir)
        await self.empty_dirs(reset_dirs, chmod=False)

        if self._install_registered_skills:
            await self._install_task_skills()

        await self._on_environment_started()
        if self._collect_agent_trajectory:
            self._trajectory_sync_task = asyncio.create_task(
                self._sync_trajectory_loop(),
                name=f"mlplatform-trajectory-sync-{self.session_id}",
            )
        self.logger.info(
            "Environment started for %s; trial directories reset.",
            self._job_label(),
        )

    async def stop(self, delete: bool) -> None:
        """Clean up trial artifacts and stop a job owned by this environment."""
        del delete  # Platform teardown policy is handled by _stop_owned_job.
        await self._stop_trajectory_sync()
        await self._on_environment_stopping()
        # Best-effort cleanup of files staged under /tmp.
        try:
            await self._exec_cmd_platform(
                "rm -f /tmp/.hb-transfer-* /tmp/upload-*.b64 2>/dev/null; true",
                timeout_sec=15,
            )
        except (OSError, RuntimeError, subprocess.SubprocessError, TimeoutError) as exc:
            self.logger.debug("best-effort transfer cleanup skipped: %s", exc)

        workdir = self.task_env_config.workdir or "/app"
        if self._requires_workdir_lock():
            await self._release_workdir_lock(workdir)
        self.logger.info("Environment stopped for %s.", self._job_label())
        await self._stop_owned_job()

    # ------------------------------------------------------------------
    # File transfer over the exec channel
    # ------------------------------------------------------------------

    async def _resolve_upload_chunk_bytes(self) -> int:
        """Probe once whether the exec channel carries large single commands.

        Probes once whether the channel supports 64 KiB chunks cleanly and caches the chunk size.
        """
        cached = getattr(self, "_upload_chunk_bytes_cache", None)
        if cached:
            return cached
        chosen = _UPLOAD_CHUNK_BYTES
        if _FAST_UPLOAD_CHUNK_BYTES > _UPLOAD_CHUNK_BYTES:
            probe_payload = "A" * (_FAST_UPLOAD_CHUNK_BYTES * 4 // 3)
            probe_path = str(_REMOTE_STAGE_DIR / f".hb-chunk-probe-{uuid.uuid4().hex}")
            try:
                await self._exec_cmd_platform(
                    f"printf '%s' {shlex.quote(probe_payload)} "
                    f"> {shlex.quote(probe_path)}",
                    timeout_sec=60,
                )
                size_result = await self._exec_cmd_platform(
                    f"wc -c < {shlex.quote(probe_path)}; rm -f {shlex.quote(probe_path)}",
                    timeout_sec=30,
                )
                fields = (size_result.stdout or "").split()
                if (
                    fields
                    and fields[0].isdigit()
                    and int(fields[0]) == len(probe_payload)
                ):
                    chosen = _FAST_UPLOAD_CHUNK_BYTES
            except Exception:  # noqa: BLE001 - fall back to conservative chunk size on probe error
                chosen = _UPLOAD_CHUNK_BYTES
        self._upload_chunk_bytes_cache = chosen
        self.logger.info("Upload chunk size resolved to %d bytes", chosen)
        return chosen

    async def upload_file(
        self,
        source_path: Path | str,
        target_path: str,
        pod_name: str | None = None,
    ) -> None:
        """Upload a file via chunked base64 and verify its remote SHA256."""
        source = Path(source_path)
        if not source.exists() or not source.is_file():
            raise FileNotFoundError(f"Source file not found: {source}")

        data = source.read_bytes()
        expected_sha256 = hashlib.sha256(data).hexdigest()
        if not data:
            result = await self._exec_cmd_platform(
                f"mkdir -p {shlex.quote(str(PurePosixPath(target_path).parent))} "
                f"&& : > {shlex.quote(target_path)} "
                f"&& sha256sum {shlex.quote(target_path)} | cut -d' ' -f1",
                timeout_sec=15,
                pod_name=pod_name,
            )
            if expected_sha256 not in (result.stdout or "").split():
                raise RuntimeError(f"Failed to upload empty file {target_path}")
            return

        b64 = base64.b64encode(data).decode("ascii")
        stage_b64 = str(_REMOTE_STAGE_DIR / f"upload-{uuid.uuid4().hex}.b64")
        stage_parts = f"{stage_b64}.parts"
        remote_tmp = f"{target_path}.hb-upload-{uuid.uuid4().hex}"

        # Write the base64 text in chunks, then decode.  Using printf
        # (not echo) avoids adding newlines between chunks.
        chunk_bytes = await self._resolve_upload_chunk_bytes()
        chunk_size = chunk_bytes * 4 // 3  # base64 chars per chunk
        total_parts = (len(b64) + chunk_size - 1) // chunk_size
        try:
            for part_index, i in enumerate(range(0, len(b64), chunk_size)):
                if part_index and part_index % 25 == 0:
                    self.logger.info(
                        "Uploading %s: part %d/%d",
                        target_path,
                        part_index,
                        total_parts,
                    )
                chunk = b64[i : i + chunk_size]
                part_path = f"{stage_parts}/{part_index:06d}"
                # Use a heredoc-less approach: printf with the chunk as
                # a single argument.  shlex.quote handles any special
                # chars (base64 only has [A-Za-z0-9+/=] anyway).
                cmd = (
                    f"mkdir -p {shlex.quote(stage_parts)} && "
                    f"printf '%s' {shlex.quote(chunk)} "
                    f"> {shlex.quote(part_path)}"
                )

                async def _write_chunk(
                    cmd: str = cmd, part_path: str = part_path, chunk: str = chunk
                ) -> None:
                    await self._exec_cmd_platform(
                        cmd, timeout_sec=30, pod_name=pod_name
                    )
                    size_result = await self._exec_cmd_platform(
                        f"wc -c < {shlex.quote(part_path)}",
                        timeout_sec=15,
                        pod_name=pod_name,
                    )
                    if str(len(chunk)) not in (size_result.stdout or "").split():
                        raise TransientError(
                            f"expected {len(chunk)} base64 bytes"
                        )

                await retry_async(
                    _write_chunk,
                    what=f"stage upload chunk for {target_path}",
                    attempts=10,
                    delay_sec=2.0,
                    backoff=1.0,
                    retry_on=(TransientError,),
                )

            target_parent = str(PurePosixPath(target_path).parent)
            # Zero-padded chunk filenames preserve order while keeping command length bounded.
            await self._exec_cmd_platform(
                f"mkdir -p {shlex.quote(target_parent)} "
                f"&& cat {shlex.quote(stage_parts)}/[0-9]* "
                f"| base64 -d > {shlex.quote(remote_tmp)} "
                f"&& mv {shlex.quote(remote_tmp)} {shlex.quote(target_path)}",
                timeout_sec=60,
                pod_name=pod_name,
            )
            async def _verify_checksum() -> None:
                checksum_result = await self._exec_cmd_platform(
                    f"sha256sum {shlex.quote(target_path)} | cut -d' ' -f1",
                    timeout_sec=15,
                pod_name=pod_name,
                )
                if expected_sha256 not in (checksum_result.stdout or "").split():
                    raise TransientError(
                        checksum_result.stderr or checksum_result.stdout or ""
                    )

            await retry_async(
                _verify_checksum,
                what=f"verify uploaded file {target_path}",
                attempts=10,
                delay_sec=2.0,
                backoff=1.0,
                retry_on=(TransientError,),
            )

            # Base64 staging creates a fresh regular file and therefore drops
            # executable bits. Preserve executability explicitly so uploaded
            # entrypoints do not depend on a separate, one-shot chmod command.
            if source.stat().st_mode & 0o111:

                async def _preserve_executable() -> None:
                    executable = await self._exec_cmd_platform(
                        f"chmod +x {shlex.quote(target_path)} "
                        f"&& test -x {shlex.quote(target_path)}",
                        timeout_sec=15,
                        pod_name=pod_name,
                    )
                    if executable.return_code != 0:
                        raise TransientError(
                            executable.stderr or executable.stdout or ""
                        )

                await retry_async(
                    _preserve_executable,
                    what=f"preserve executable mode for {target_path}",
                    attempts=3,
                    delay_sec=2.0,
                    backoff=1.0,
                    retry_on=(TransientError,),
                )
        finally:
            # Staging cleanup is best-effort after SHA256 verification succeeds.
            try:
                await self._exec_cmd_platform(
                    f"rm -rf {shlex.quote(stage_parts)} "
                    f"{shlex.quote(stage_b64)} {shlex.quote(remote_tmp)}",
                    timeout_sec=15,
                    pod_name=pod_name,
                )
            except (OSError, RuntimeError, subprocess.SubprocessError, TimeoutError) as exc:
                # This runs in a finally block, so raising here would either fail an
                # upload the checksum already verified or replace the real upload
                # error with a cleanup error. Only a timeout was tolerated before,
                # and a pod that disappears raises something else entirely.
                self.logger.warning(
                    "Upload staging cleanup failed, skipping best-effort removal of %s: %s",
                    target_path, exc,
                )

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        """Download a pod file to the host: gzip once, then chunked base64.

        Compresses remotely to a staging file and streams 256 KiB base64 chunks with
        per-chunk retries so large downloads stay bounded per exec call.
        """
        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)

        stage = f"/tmp/.harbor-dl-{uuid.uuid4().hex}.gz"
        chunk_bytes = 256 * 1024

        async def _retry_exec(command: str, *, what: str) -> str:
            async def _op() -> str:
                result = await self._exec_cmd_platform(command, timeout_sec=300, user="root")
                if result.return_code != 0:
                    raise TransientError(
                        (result.stderr or result.stdout or "")[-500:]
                    )
                return result.stdout or ""

            return await retry_async(
                _op,
                what=f"{what} for {source_path}",
                attempts=3,
                delay_sec=10.0,
                backoff=2.0,
                retry_on=(TransientError,),
                logger=self.logger,
            )

        try:
            stdout = await _retry_exec(
                f"gzip -c {shlex.quote(source_path)} > {stage} && "
                f"stat -c %s {stage}",
                what="stage gzip",
            )
            size = None
            for line in reversed(stdout.splitlines()):
                if line.strip().isdigit():
                    size = int(line.strip())
                    break
            if size is None:
                raise RuntimeError(
                    f"Failed to size staged download for {source_path}: "
                    f"{stdout[-300:]!r}"
                )
            # Stream chunks to a temporary file, verify gzip CRC, then atomically replace target.
            with tempfile.TemporaryFile(dir=target.parent) as compressed:
                for index in range((size + chunk_bytes - 1) // chunk_bytes):
                    stdout = await _retry_exec(
                        f"dd if={stage} bs={chunk_bytes} skip={index} count=1 "
                        "2>/dev/null | base64 -w0",
                        what=f"download chunk {index}",
                    )
                    candidates = [line.strip() for line in stdout.splitlines()
                                  if line.strip() and re.fullmatch(r"[A-Za-z0-9+/=]+", line.strip())]
                    if not candidates:
                        raise RuntimeError(f"Failed to download {source_path}: chunk {index} returned no base64 payload")
                    compressed.write(base64.b64decode(max(candidates, key=len), validate=True))
                if compressed.tell() != size:
                    raise RuntimeError(f"Failed to download {source_path}: reassembled {compressed.tell()} bytes, expected {size}")
                compressed.seek(0)
                temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.partial")
                try:
                    with gzip.GzipFile(fileobj=compressed) as decoded, temporary.open("wb") as output:
                        shutil.copyfileobj(decoded, output, length=1024 * 1024)
                    temporary.replace(target)
                finally:
                    temporary.unlink(missing_ok=True)
        finally:
            # The payload checksum and local write above define download
            # success.  Cleanup is deliberately best-effort: a pod can become
            # unreachable immediately after the file has been transferred, and
            # an rm timeout must not turn a valid artifact into a transport
            # failure (or mask the original exception).
            # Skip remote cleanup if already cancelling so CancelledError is never masked.
            if not asyncio.current_task().cancelling():
                try:
                    async with asyncio.timeout(_DOWNLOAD_CLEANUP_TIMEOUT_SEC):
                        cleanup = await self._exec_cmd_platform(
                            f"rm -f {stage}", timeout_sec=_DOWNLOAD_CLEANUP_TIMEOUT_SEC, user="root"
                        )
                    if cleanup.return_code != 0:
                        self.logger.warning("download cleanup failed for %s: %s", source_path, cleanup.stderr)
                except (OSError, RuntimeError, subprocess.SubprocessError, TimeoutError) as exc:
                    self.logger.warning("download staging cleanup skipped for %s: %s", source_path, exc)

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        """Upload a directory (file-by-file if flat, or tar-archived when nested)."""
        source = Path(source_dir)
        if not source.exists() or not source.is_dir():
            raise FileNotFoundError(f"Source directory not found: {source}")

        children = sorted(source.iterdir())
        if all(child.is_file() for child in children):
            created = await self._exec_cmd_platform(
                f"mkdir -p {shlex.quote(target_dir)}", timeout_sec=30
            )
            if created.return_code != 0:
                raise RuntimeError(
                    f"Failed to create uploaded dir {target_dir}: "
                    f"{created.stderr or created.stdout}"
                )
            for child in children:
                await self.upload_file(
                    child, str(PurePosixPath(target_dir) / child.name)
                )
            return

        with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf:
            tar_path = Path(tf.name)

        import tarfile

        try:
            completion_name = f".hb-upload-complete-{uuid.uuid4().hex}"
            completion_value = uuid.uuid4().hex.encode()
            with tarfile.open(tar_path, "w:gz") as tar:
                # Add the directory's contents directly (no "." entry) so tar
                # doesn't try to chmod/utime the target directory (which is
                # root-owned while we run as the non-root pod user).
                for child in children:
                    tar.add(child, arcname=child.name)
                # The final archive member lets a separate short command prove
                # extraction reached the end even when a lossy transport drops
                # the long tar command's stdout and reports the wrong rc.
                completion_info = tarfile.TarInfo(completion_name)
                completion_info.size = len(completion_value)
                tar.addfile(completion_info, io.BytesIO(completion_value))

            remote_tar = str(
                _REMOTE_STAGE_DIR / f".hb-transfer-{uuid.uuid4().hex}.tar.gz"
            )
            try:
                await self.upload_file(tar_path, remote_tar)
                # --no-same-owner / --no-same-permissions / -m /
                # --no-overwrite-dir: we run as the non-root pod user and the
                # target dir (e.g. /solution) is usually root-owned, so tar
                # must not try to restore its ownership / mtime / mode.
                result = await self._exec_cmd_platform(
                    f"mkdir -p {shlex.quote(target_dir)} "
                    f"&& tar xzf {shlex.quote(remote_tar)} "
                    f"-C {shlex.quote(target_dir)} "
                    f"--no-same-owner --no-same-permissions -m --no-overwrite-dir",
                    timeout_sec=120,
                )
                completion_path = str(PurePosixPath(target_dir) / completion_name)
                verified = ExecResult(stdout="", stderr="", return_code=1)
                try:
                    for attempt in range(1, 7):
                        verified = await self._exec_cmd_platform(
                            f"cat {shlex.quote(completion_path)}", timeout_sec=30
                        )
                        if completion_value.decode() in (verified.stdout or ""):
                            break
                        if attempt < 6:
                            await asyncio.sleep(2)
                    if completion_value.decode() not in (verified.stdout or ""):
                        raise RuntimeError(
                            f"Failed to extract uploaded dir into {target_dir}: "
                            f"{result.stderr or result.stdout}"
                        )
                finally:
                    await self._exec_cmd_platform(
                        f"rm -f {shlex.quote(completion_path)}", timeout_sec=15
                    )
            finally:
                await self._exec_cmd_platform(
                    f"rm -f {shlex.quote(remote_tar)}", timeout_sec=15
                )
        finally:
            tar_path.unlink(missing_ok=True)

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        """Archive and download a remote directory as root without changing source permissions."""
        target = Path(target_dir)
        target.mkdir(parents=True, exist_ok=True)

        remote_tar = str(_REMOTE_STAGE_DIR / f".hb-transfer-{uuid.uuid4().hex}.tar.gz")
        try:
            result = await self._exec_cmd_platform(
                f"tar czf {shlex.quote(remote_tar)} -C {shlex.quote(source_dir)} .",
                timeout_sec=120,
                user="root",
            )
            # GNU tar exits 1 for non-fatal live-directory changes during archiving; only rc>=2 is fatal.
            if result.return_code not in (0, 1):
                raise RuntimeError(
                    f"Failed to tar remote dir {source_dir}: "
                    f"{result.stderr or result.stdout}"
                )
            if result.return_code == 1:
                self.logger.warning(
                    "Source directory changed while archiving %s; continuing on non-fatal tar warning: %s",
                    source_dir,
                    (result.stderr or result.stdout or "")[-300:],
                )

            with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf:
                local_tar = Path(tf.name)
            try:
                await self.download_file(remote_tar, local_tar)
                import tarfile

                with tarfile.open(local_tar, "r:gz") as tar:
                    tar.extractall(path=target, filter="data")
            finally:
                local_tar.unlink(missing_ok=True)
        finally:
            await self._exec_cmd_platform(
                f"rm -f {shlex.quote(remote_tar)}", timeout_sec=15, user="root"
            )
