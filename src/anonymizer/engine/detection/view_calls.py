# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One model call per view of a Record text, each retried once, gathered in view order.

The detector column (and, later, the augmenter) calls this with one coroutine factory per view. A view whose call
raises is called again; a view that fails every attempt fails the whole Record with a ``ViewCallError`` that names
the step and the view, never the Record text or the model's error text.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Generic, TypeVar

from anonymizer.config.anonymizer_config import MIN_DETECTOR_VIEW_CHARS
from anonymizer.engine.detection.views import ViewRange, split_views, view_overlap_chars
from anonymizer.engine.ndd.context_budget import PreparedAttempt, guarded_agenerate, prepare_attempt, reject_oversize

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


def view_trace(views: Sequence[ViewRange], outcomes: Sequence[ViewOutcome[T]], support: Sequence[Sequence[int]]) -> str:
    """One entry per due read, including unsuccessful attempts and its supported zero-based result positions.

    Detector positions initially index the alias-local parsed list. Fan-in and parsing remap them to seed
    observations, keeping alias-local positions in the raw read columns. Augmenter positions directly index the
    augmentation observations. Attempts refer to
    logical view calls, not the provider's internal transport retries. No source text is copied into the trace.
    """
    if [outcome.view for outcome in outcomes] != list(views):
        raise ValueError("View outcomes do not match the original read plan")
    return json.dumps(
        [
            {
                **asdict(outcome.view),
                "attempt": attempt,
                "answered": attempt == outcome.attempts,
                "support": list(indices) if attempt == outcome.attempts else [],
            }
            for outcome, indices in zip(outcomes, support, strict=True)
            for attempt in range(1, outcome.attempts + 1)
        ]
    )


@dataclass
class PlannedRead:
    """A rendered view and its first-attempt admission. A retry gets its own transport check."""

    options: dict[str, Any] = field(repr=False)
    prepared: PreparedAttempt | None = field(repr=False)

    async def send(self, facade: Any) -> tuple[Any, Any]:
        prepared, self.prepared = self.prepared, None
        return await guarded_agenerate(facade, prepared=prepared, **self.options)


def plan_reads(
    text: str,
    view_chars: int | None,
    facade: Any,
    request: Callable[[str], dict[str, Any]],
) -> dict[ViewRange, PlannedRead]:
    """Size all reads against the same source before sending the first one.

    A narrower plan recomputes the partition, including both overlaps. A disabled split or a read too
    small to retain an overlap fails the row locally. The transport rechecks every correction as well.
    """
    width = min(view_chars, len(text)) if view_chars else 0
    while True:
        views = split_views(text, max_chars=width, overlap_chars=view_overlap_chars(width))
        reads = {}
        for view in views:
            options = request(text[view.read_start : view.read_end])
            prepared = prepare_attempt(facade, **options)
            if prepared.fits is False:
                break
            # Unknown deployments retain the configured character bound.
            reads[view] = PlannedRead(options, prepared)
        else:
            return reads
        # Keep the minimum supported overlap. Cutting below it could fragment even an ordinary identifier.
        if width <= MIN_DETECTOR_VIEW_CHARS:
            reject_oversize(facade)
        width = max(MIN_DETECTOR_VIEW_CHARS, width // 2)
