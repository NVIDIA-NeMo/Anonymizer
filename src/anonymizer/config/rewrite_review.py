# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inputs and verdicts for local evaluation in the stock Rewrite loop."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from anonymizer.engine.graph_core.span import Span
from anonymizer.engine.graph_core.values import Datum

if TYPE_CHECKING:
    from anonymizer.engine.rewrite.name_evidence import NameMatch


@dataclass(frozen=True, slots=True, repr=False)
class _SourceNames:
    grant: object
    revision: int
    matches: tuple[NameMatch, ...]


@dataclass(frozen=True, slots=True, repr=False)
class RewriteFinding:
    """A verdict issued by a review. The opaque target reference grants no further source access."""

    target: object
    revision: int
    satisfied: bool | None
    reason: str
    repair: bool
    source_span: Span | None
    candidate_span: Span | None
    original: str | None
    _names: _SourceNames | None = field(default=None, kw_only=True)

    @property
    def name_matches(self) -> tuple[NameMatch, ...]:
        """Source and candidate offsets for retained names and email components, in candidate order."""
        return self._names.matches if self._names else ()

    def _valid_name_failure(self) -> bool:
        return (
            self._names is not None
            and self._names.grant is self.target
            and type(self.revision) is int
            and self.revision == self._names.revision
            and bool(self.name_matches)
            and self.satisfied is False
            and self.repair is True
            and self.reason == "retained_source_name"
            and self.original is self.source_span is self.candidate_span is None
        )


@dataclass(frozen=True, slots=True, repr=False)
class RewriteReview:
    """An evaluator sees one field and one candidate. All ranges are half-open character offsets."""

    target: Datum
    candidate: str
    revision: int
    selected: tuple[Span, ...]
    preserved: tuple[Span, ...]
    # Each invocation gets a unique grant, even when the text or revision repeats.
    _grant: object = field(default_factory=object, init=False)

    @property
    def source(self) -> str:
        return self.target.text

    def finding(
        self,
        satisfied: bool | None,
        *,
        reason: str = "",
        repair: bool = False,
        source_span: Span | None = None,
        candidate_span: Span | None = None,
    ) -> RewriteFinding:
        """Assess the declared ranges, optionally identifying one disputed range for repair."""
        if satisfied is not None and type(satisfied) is not bool:
            raise TypeError("A Rewrite verdict must be True, False or None")
        if type(repair) is not bool or (repair and satisfied is not False) or not isinstance(reason, str):
            raise ValueError("Only a failed verdict may request repair")
        if source_span is not None and source_span not in (self.preserved or self.selected):
            raise ValueError("Finding refers to an unauthorized source range")
        if candidate_span is not None and (
            not isinstance(candidate_span, Span) or candidate_span.end > len(self.candidate)
        ):
            raise ValueError("Finding refers to an invalid candidate range")
        return RewriteFinding(
            self._grant,
            self.revision,
            satisfied,
            reason,
            repair,
            source_span,
            candidate_span,
            self.source[source_span.slice] if source_span is not None else None,
        )

    def accepts(self, finding: RewriteFinding) -> bool:
        """Reject stale findings and check the source slice before sending it to a repairer."""
        if finding._names is not None:
            return finding.target is self._grant and finding.revision == self.revision and finding._valid_name_failure()
        return (
            finding.target is self._grant
            and type(finding.revision) is int
            and finding
            == self.finding(
                finding.satisfied,
                reason=finding.reason,
                repair=finding.repair,
                source_span=finding.source_span,
                candidate_span=finding.candidate_span,
            )
        )


RewriteEvaluator = Callable[[RewriteReview], RewriteFinding]
RewriteRepair = Callable[[str, RewriteFinding, int], str]


def check_callback(callback: Callable[..., object] | None, arity: int) -> None:
    """Reject unsupported callbacks before any detection or model work."""
    if callback is None:
        return
    if inspect.iscoroutinefunction(callback) or inspect.iscoroutinefunction(getattr(callback, "__call__", None)):
        raise ValueError("Rewrite callbacks must be synchronous")
    try:
        inspect.signature(callback).bind(*([None] * arity))
    except (TypeError, ValueError):
        raise ValueError(f"Rewrite callback must accept {arity} positional argument(s)") from None


def check_source_names(view: RewriteReview) -> RewriteFinding:
    """Check for source names, email addresses and retained mailbox or domain components.

    This optional local evaluator uses contextual cues in the original field. It can miss
    names and flag ordinary words. Pair it with mask_source_names to request local edits
    within the existing repair budget. A failed check alone cannot qualify a candidate.
    """
    from anonymizer.engine.rewrite.name_evidence import source_names

    if view.preserved:
        raise ValueError("Source name review cannot infer where preserved text moved")
    matches = source_names(view.source, selected=view.selected).retained(view.candidate)
    if not matches:
        return view.finding(True)
    failure = view.finding(False, reason="retained_source_name", repair=True)
    return replace(failure, _names=_SourceNames(failure.target, failure.revision, matches))


def mask_source_names(candidate: str, finding: RewriteFinding, attempts_left: int) -> str:
    """Mask the matched candidate ranges locally. The revised text still needs evaluation."""
    from anonymizer.engine.rewrite.name_evidence import mask_retained

    if type(attempts_left) is not int or attempts_left < 0 or not finding._valid_name_failure():
        raise ValueError("Expected a current source name finding and a repair attempt")
    return mask_retained(candidate, finding.name_matches)
