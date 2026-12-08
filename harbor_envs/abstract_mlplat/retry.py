"""Shared asynchronous retry primitive for ML platform environment operations.

Operations signal retryable failure by raising an exception in *retry_on* (typically
:class:`TransientError`). Readiness polling loops manage their own wait semantics.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable


class TransientError(RuntimeError):
    """Marks a transient attempt failure that should be retried."""


async def retry_async[T](
    operation: Callable[[], Awaitable[T]],
    *,
    what: str,
    attempts: int = 3,
    delay_sec: float = 2.0,
    backoff: float = 2.0,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
    logger: logging.Logger | None = None,
) -> T:
    """Run *operation* up to *attempts* times with exponential backoff ``delay_sec * backoff**(n-1)``.

    Only exceptions matching *retry_on* trigger retries; all others propagate immediately.
    """
    last_error: BaseException | None = None
    for attempt in range(1, attempts + 1):
        try:
            return await operation()
        except retry_on as exc:
            last_error = exc
            if logger is not None:
                logger.warning(
                    "%s failed (attempt %d/%d): %s", what, attempt, attempts, exc
                )
            if attempt < attempts:
                await asyncio.sleep(delay_sec * backoff ** (attempt - 1))
    raise RuntimeError(
        f"{what} failed after {attempts} attempts: {last_error}"
    ) from last_error
