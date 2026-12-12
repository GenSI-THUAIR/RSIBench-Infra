"""Track verifier phase deadlines, exceptions, and cancellations using a monotonic clock without altering scores.

Args: receipt directory, phase name, and budget in seconds; nested phases cannot extend parent deadlines.
Example: async with phase(path, 'gate', 60): await gate()
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from contextvars import ContextVar
import json
import math
from pathlib import Path
import time
import uuid

_deadline: ContextVar[float | None] = ContextVar("verifier_phase_deadline", default=None)


@asynccontextmanager
async def phase(path: Path, name: str, seconds: float | None = None, *, cleanup: bool = False):
    """Enforce parent deadline bounds; cleanup phases require an explicit finite budget."""
    if cleanup and seconds is None:
        raise ValueError("cleanup requires a finite budget")
    if seconds is not None and (not math.isfinite(seconds) or seconds <= 0):
        raise ValueError("phase budget must be positive and finite")
    started, wall = time.monotonic(), time.time()
    parent = None if cleanup else _deadline.get()
    deadline = started + seconds if seconds is not None else parent
    if parent is not None and deadline is not None:
        deadline = min(parent, deadline)
    record = {"schema": "verifier-phase/1", "id": uuid.uuid4().hex, "phase": name,
              "started_at_unix": wall, "budget_sec": seconds,
              "deadline_at_unix": None if deadline is None else wall + deadline - started,
              "effective_budget_sec": None if deadline is None else max(0, deadline - started),
              "status": "RUNNING", "cleanup": cleanup}
    path.mkdir(parents=True, exist_ok=True)

    def write():
        # Write one file per phase ID so concurrent gate/performance phases do not overwrite each other.
        output = path / f"{record['id']}.json"
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(output)

    write()
    context = _deadline.set(deadline)
    timer = asyncio.timeout_at(deadline)
    try:
        async with timer:
            yield
        record["status"] = "COMPLETED"
    except BaseException as exc:
        record.update(status="TIMED_OUT" if timer.expired() else
                      "CANCELLED" if isinstance(exc, asyncio.CancelledError) else "FAILED",
                      error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        # One clock reading, so elapsed, remaining, and overran all describe the same instant.
        # The overrun is recorded because neither clamped field can express it: a phase that spends
        # its deadline inside one synchronous call is never interrupted and still completes, and a
        # child opened after an inherited deadline has passed reports an effective budget of zero.
        ended = time.monotonic()
        record.update(elapsed_sec=ended - started,
                      remaining_sec=None if deadline is None else max(0, deadline - ended),
                      overran_sec=None if deadline is None else max(0, ended - deadline))
        _deadline.reset(context)
        write()
