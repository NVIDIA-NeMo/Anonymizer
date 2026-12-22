# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One model call per view of a Record text, each retried once, gathered in view order.

The detector column (and, later, the augmenter) calls this with one coroutine factory per view. A view whose call
raises is called again; a view that fails every attempt fails the whole Record with a ``ViewCallError`` that names
the step and the view, never the Record text or the model's error text.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

from anonymizer.engine.detection.views import ViewRange

logger = logging.getLogger("anonymizer.detection.views")

VIEW_CALL_RETRIES = 1
"""How many times a failed view call is made again before the Record fails."""

T = TypeVar("T")


class ViewCallError(RuntimeError):
    """A view failed every attempt; the message names the step and the view only."""

    def __init__(self, *, step: str, view_index: int, view_count: int, attempts: int, error_type: str) -> None:
        super().__init__(
            f"{step}: view {view_index + 1} of {view_count} failed after {attempts} attempt(s) ({error_type})"
        )
        self.step = step
        self.view_index = view_index
        self.attempts = attempts


@dataclass(frozen=True)
class ViewOutcome(Generic[T]):
    """One view's result and how many attempts it took."""

    view: ViewRange
    value: T
    attempts: int


class ViewReplyError(ValueError):
    """A view's reply could not be read (wrong shape, a span past the view). The only failure ``call_per_view``
    retries by default."""


async def call_per_view(
    views: Sequence[ViewRange],
    call: Callable[[ViewRange], Awaitable[T]],
    *,
    step: str,
    max_parallel: int = 1,
    retries: int = VIEW_CALL_RETRIES,
    retry_on: tuple[type[Exception], ...] = (ViewReplyError,),
) -> list[ViewOutcome[T]]:
    """Run ``call`` once per view, at most ``max_parallel`` at a time, and return the outcomes in view order.

    Only an exception of a ``retry_on`` type counts as a failed attempt: the view is attempted ``1 + retries`` times,
    and when its last attempt fails a ``ViewCallError`` naming the step and the view is raised. Any other exception,
    such as a model provider error, is not retried or wrapped: the remaining views are cancelled and it is re-raised
    unchanged, so the caller's scheduler classifies it as it would a single call's. When several views fail before the
    others are cancelled, the lowest-numbered one's exception is raised.
    """
    gate = asyncio.Semaphore(max(1, max_parallel))

    async def one(view: ViewRange) -> ViewOutcome[T]:
        for attempt in range(1, retries + 2):
            try:
                async with gate:
                    value = await call(view)
            except retry_on as exc:
                logger.warning(
                    "%s: view %d of %d attempt %d failed: %s",
                    step,
                    view.index + 1,
                    len(views),
                    attempt,
                    type(exc).__name__,
                )
                if attempt > retries:
                    raise ViewCallError(
                        step=step,
                        view_index=view.index,
                        view_count=len(views),
                        attempts=attempt,
                        error_type=type(exc).__name__,
                    ) from exc
                continue
            return ViewOutcome(view=view, value=value, attempts=attempt)
        raise AssertionError("unreachable")

    tasks: list[asyncio.Task[ViewOutcome[T]]] = []
    try:
        async with asyncio.TaskGroup() as group:
            tasks.extend(group.create_task(one(view)) for view in views)
    except BaseExceptionGroup as failures:
        # Among the views that failed before the others were cancelled, the lowest-numbered decides; its exception
        # is re-raised as it was.
        for task in tasks:
            if task.done() and not task.cancelled() and task.exception() is not None:
                raise task.exception() from None  # ty: ignore[invalid-raise]
        raise failures.exceptions[0] from None
    return [task.result() for task in tasks]
