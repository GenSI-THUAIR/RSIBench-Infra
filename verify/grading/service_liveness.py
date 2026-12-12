"""Monitor serving liveness during readiness and driver execution without altering candidate rewards.

Arguments: explicit rank/pod mappings, probe callback, and async work; never creates or retries remote jobs.
Example: await run_with_service_watch(work, check, evidence_path=path)
"""

from __future__ import annotations

import asyncio
from asyncio import sleep as _watch_sleep
import json
import re
import shlex
import subprocess
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import TypeVar

from verify.delivery.patch_eval import exec_detail, failure_log_tail, log_note, pod_label

T = TypeVar("T")

# Where serve_controller._launch writes the rc/PID state and the stdout of every rank.
LAUNCH_DIR = "/workspace/deploy"
# Budget for the log tail of an exited rank: the verdict is already decided, and the probe this
# check runs beside it allows 30s, so the explanation may not cost more than a fraction of that.
LAUNCH_LOG_TAIL_SEC = 5


class ServiceExitedError(RuntimeError):
    """The service exited; exit code alone does not distinguish candidate bugs from infra faults."""


class ServiceProbeError(RuntimeError):
    """Liveness probe missing or transport failed; service state is unconfirmed."""


async def check_ray_launches(environment, python: str, count: int) -> None:
    """Query every rank through the launcher's Ray namespace/actor names instead of only rank 0.

    Unlike `check_launches`, the log tail that explains an exited rank is not read off a pod here:
    the rank's own Ray actor read it and returned it inside the status, so there is no fetch that
    could fail. It can still be empty - the actor reports a log it could not find, or found empty,
    as an empty string - so it is rendered through the shared `log_note` and reads as the same
    note an operator meets on either route instead of leaving the message ending at its colon.
    """
    try:
        async with asyncio.timeout(45):
            result = await environment.exec(
                f"{shlex.quote(python)} /logs/verifier/ray_service_probe.py {count}", cwd="/tmp", timeout_sec=40)
    except (OSError, RuntimeError, TimeoutError, subprocess.SubprocessError) as exc:
        raise ServiceProbeError(f"Ray status probe failed: {exc}") from exc
    frames = [line[len('HARBOR_RAY_STATUS='):] for line in (result.stdout or '').splitlines() if line.startswith('HARBOR_RAY_STATUS=')]
    if result.return_code or len(frames) != 1:
        raise ServiceProbeError(f"Ray status missing: {result.stderr or result.stdout}")
    try:
        rows = json.loads(frames[0])
    except ValueError as exc:
        raise ServiceProbeError('Malformed Ray status') from exc
    if not isinstance(rows, list) or len(rows) != count or any(not isinstance(row, dict) for row in rows):
        raise ServiceProbeError('Ray status topology mismatch')
    if [row.get('rank') for row in rows] != list(range(count)):
        raise ServiceProbeError('Ray status rank mismatch')
    for row in rows:
        rc = row.get('launch_rc')
        if type(row.get('running')) is not bool or (rc is not None and type(rc) is not int):
            raise ServiceProbeError('Ray status invalid process evidence')
        if rc not in (None, 0) or (rc is None and not row['running']):
            raise ServiceExitedError(
                f"Ray rank-{row['rank']} ({row.get('host')}) "
                f"service_failed rc={rc}: {log_note(row.get('tail'))}")


async def check_launches(environment, pods: Sequence[str | None], *, label: str) -> None:
    """Check controller rc/PID state; a single probe failure never fabricates a service exit.

    Both routes drive this check, so each rejection names the rank, the pod it was probed on
    through the shared `pod_label` - a single-node topology probes the job's only pod without
    naming it - and, for a probe that answered without printing, the exit code `exec_detail`
    quotes where the output belongs. The log tail that explains an exited rank is read through
    the shared `failure_log_tail`, on that rank's own pod and on this check's own budget, so a
    tail that is empty or cannot be read carries the same note an operator reads on either route
    and never replaces the exit code this check already holds.
    """
    if not pods or len(set(pods)) != len(pods):
        raise ValueError(f"Invalid service topology: {pods}")
    for rank, pod in enumerate(pods):
        prefix = f"{LAUNCH_DIR}/rank-{rank}"
        command = (
            f"if test -f {prefix}.rc; then cat {prefix}.rc; "
            f"elif test -s {prefix}.pid; then read -r pid < {prefix}.pid; "
            'if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; '
            "then echo RUNNING; else echo DEAD; fi; else echo UNKNOWN; fi"
        )
        try:
            async with asyncio.timeout(30):
                probe = await environment.exec(command, cwd="/tmp", timeout_sec=30, pod_name=pod)
        except (OSError, RuntimeError, TimeoutError, subprocess.SubprocessError) as exc:
            raise ServiceProbeError(
                f"{label} rank-{rank} ({pod_label(pod)}) probe failed: {exc}") from exc
        marker = (probe.stdout or "").strip()
        if probe.return_code != 0 or not (marker in {"RUNNING", "DEAD"} or re.fullmatch(r"-?\d+", marker)):
            raise ServiceProbeError(
                f"{label} rank-{rank} ({pod_label(pod)}) status unconfirmed: {exec_detail(probe)}")
        # Legacy launch contracts allow daemonized rc=0; endpoint ownership is verified separately.
        if marker in {"RUNNING", "0"}:
            continue
        detail = await failure_log_tail(
            environment, f"rank-{rank}", LAUNCH_DIR,
            pod_name=pod, timeout_sec=LAUNCH_LOG_TAIL_SEC,
        )
        raise ServiceExitedError(
            f"{label} rank-{rank} ({pod_label(pod)}) service_failed rc={marker}: {detail}")


async def run_with_service_watch(
    work: Callable[[], Awaitable[T]], check: Callable[[], Awaitable[None]], *,
    evidence_path: Path, interval_sec: float = 10, probe_attempts: int = 3,
    probe_failure_grace_sec: float = 120,
) -> T:
    """Watch service liveness while preserving the primary driver failure cause.

    ``ServiceExitedError`` confirms a service exit and aborts the driver immediately.
    ``ServiceProbeError`` means status is currently unconfirmed, so a running driver
    receives a bounded grace window to surface its real exception/result before
    raising the probe failure as infrastructure evidence.
    """
    started = time.monotonic()
    operation = watcher = None
    if probe_failure_grace_sec <= 0:
        raise ValueError("probe_failure_grace_sec must be positive")

    async def confirmed_check():
        for attempt in range(probe_attempts):
            try:
                await check()
                return
            except ServiceProbeError:
                if attempt + 1 == probe_attempts:
                    raise
                await _watch_sleep(interval_sec)

    async def watch():
        while True:
            await _watch_sleep(interval_sec)
            await confirmed_check()

    try:
        await confirmed_check()
        operation = asyncio.create_task(work())
        watcher = asyncio.create_task(watch())
        done, _ = await asyncio.wait((operation, watcher), return_when=asyncio.FIRST_COMPLETED)
        if operation in done:
            # First await the driver: a known benchmark/transport failure must
            # remain the primary cause even if the final service probe also
            # cannot reach the pod.
            try:
                value = await operation
            except Exception as original:
                try:
                    await confirmed_check()
                except ServiceExitedError as service:
                    raise service from original
                except ServiceProbeError as probe:
                    original.add_note(str(probe))
                raise
            if watcher in done:
                await watcher
            await confirmed_check()
            return value
        if watcher in done:
            try:
                await watcher
            except ServiceExitedError:
                raise
            except ServiceProbeError as probe:
                try:
                    value = await asyncio.wait_for(
                        operation, timeout=probe_failure_grace_sec
                    )
                except asyncio.TimeoutError:
                    raise probe
                except BaseException as original:
                    if isinstance(original, asyncio.CancelledError):
                        raise
                    original.add_note(str(probe))
                    raise
                raise probe
        try:
            value = await operation
        except Exception as original:
            # If connection refused coincides with confirmed service exit, preserve both in the exception chain.
            try:
                await confirmed_check()
            except ServiceExitedError as service:
                raise service from original
            except ServiceProbeError as probe:
                original.add_note(str(probe))
            raise
        await confirmed_check()
        return value
    except (ServiceExitedError, ServiceProbeError) as exc:
        evidence_path.parent.mkdir(parents=True, exist_ok=True)
        evidence_path.write_text(json.dumps({
            "schema": "service-failure/1", "status": "INFRA_ERROR",
            "responsibility": "undetermined", "error_type": type(exc).__name__,
            "error": str(exc), "elapsed_sec": time.monotonic() - started,
            "automatic_retry": False,
        }, indent=2) + "\n")
        raise
    finally:
        tasks = [task for task in (operation, watcher) if task is not None]
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
