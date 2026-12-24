# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Context binding, mention review and Session decisions."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Generator
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from itertools import islice
from typing import Any

from anonymizer.engine.graph_core.admission import PreparedProtection, _static_text
from anonymizer.engine.graph_core.evidence import _NOT_ENTERED, NodeText, _final_candidate
from anonymizer.engine.graph_core.kernel import KReview
from anonymizer.engine.graph_core.ports import MENTIONS
from anonymizer.engine.graph_core.public_kernel import kind
from anonymizer.engine.graph_core.release import _release_subset
from anonymizer.engine.graph_core.result import ContextItem, ProtectionResult, Retrieval, TargetOutcome
from anonymizer.engine.graph_core.session import DECISIONS, Decision, Session, SessionChanges
from anonymizer.engine.graph_core.steps import Limits, Workflow
from anonymizer.engine.graph_core.stock import _Stock
from anonymizer.engine.graph_core.values import (
    ContextSource,
    Datum,
    ProtectionGraph,
    mention_problem,
    rebound,
    utf8_size,
)


def _acceptance_order(graph: ProtectionGraph) -> range:
    """The target order in which decisions are accepted; the first fixes a new slot."""
    return range(len(graph.targets))


@dataclass(repr=False)
class _Projection:
    """One stock graph whose caller returns a projection of its protected targets.

    Keep only final candidates, verdicts and dependencies until the caller has checked
    its own output. An earlier, withheld use must not consume a shared decision.
    """

    graph: ProtectionGraph
    session: Session | None
    stock: _Stock | None = field(default=None, kw_only=True)
    needs_edits: bool = field(default=False, kw_only=True)
    flat: bool = field(default=False, kw_only=True)
    candidates: dict[Datum, tuple[str, TargetOutcome]] = field(default_factory=dict, init=False)
    _uses: list[tuple[Datum, Decision, str]] = field(default_factory=list, init=False)
    _owner: int = field(default_factory=threading.get_ident, init=False)
    _captured: bool = field(default=False, init=False)
    _accepted: bool = field(default=False, init=False)
    _partial_release: bool = field(default=False, init=False)

    @staticmethod
    def collecting_for(graph: ProtectionGraph, *, edits: bool = False) -> bool:
        """Only the owner of this invocation may bind a stock adapter to the active graph."""
        active = _current_projection()
        return (
            active is not None
            and active.graph is graph
            and (not edits or active.needs_edits)
            and not active._captured
            and active._owner == threading.get_ident()
        )

    @staticmethod
    def stock_for(graph: ProtectionGraph) -> _Stock | None:
        active = _current_projection()
        if active is None or not _Projection.collecting_for(graph):
            return None
        return active.stock

    @staticmethod
    def compose(graph: ProtectionGraph, workflow: Workflow) -> Workflow:
        """Apply extensions only to their own bound invocation."""
        stock = _Projection.stock_for(graph)
        if stock is None:
            return workflow
        return stock._extend(graph, workflow)

    @contextlib.contextmanager
    def collecting(self) -> Generator[ProtectionGraph]:
        scope = _ProjectionScope(self)
        token = _projection.set(scope)
        try:
            yield self.graph
            if not self._captured:
                raise RuntimeError("Missing graph projection")
        finally:
            scope.active = None
            _projection.reset(token)

    def capture(self, result: ProtectionResult, session: Session) -> None:
        stable = session if session.mode.stable_replacements else None
        if self._owner != threading.get_ident() or self._captured or stable is not self.session:
            raise RuntimeError("Unexpected graph projection")
        self._captured = True
        if self.flat:
            # No later reconstruction can narrow the graph's protected set.
            return
        self._partial_release = result.prepared.partial_release
        if result.state.cancelled or not result.consistent:
            return
        self.candidates = dict(result._candidates(protected_only=False))
        if self.session is not None:
            self._uses.extend(_decision_uses(result, projected=True))

    def projected_text(self, visible: set[Datum]) -> dict[Datum, str]:
        """A narrower projection can withhold more, but cannot split a release unit or grant protection."""
        protected = {d for d, (_, outcome) in self.candidates.items() if outcome.protected}
        if not protected.issubset(visible):
            protected, _ = _release_subset(self.graph, protected & visible, self._partial_release)
        return {d: text for d, (text, _) in self.candidates.items() if d in protected}

    def resolved(self, target: Datum, text: str, outcome: TargetOutcome) -> bool:
        """Validate a projected field against its own final text and verdict.

        A detector may append advisory evidence. A met sibling withheld by its Record remains
        resolved for inventory only, since the directly failed member prevents reconstruction.
        """
        candidate = self.candidates.get(target)
        if candidate is None or candidate[0] != text:
            return False
        original = candidate[1]
        if outcome != original and outcome != replace(original, advisories=outcome.advisories):
            return False
        if (
            outcome.terminal != "success"
            or outcome.qualification != "met"
            or outcome.available is not True
            or outcome.protected is not original.protected
            or outcome.error is not None
        ):
            return False
        if outcome.protected:
            return not outcome.withheld_by
        if not outcome.withheld_by:
            return False
        cause = outcome.withheld_by[0]
        failed = self.candidates.get(cause)
        return self.graph.record_of(cause) is self.graph.record_of(target) and (
            failed is None or failed[1].qualification != "met"
        )

    def accept(self, released: set[Datum]) -> SessionChanges:
        if not self._captured or self._accepted or self._owner != threading.get_ident():
            raise RuntimeError("Missing graph projection")
        self._accepted = True
        if self.session is None or not self._uses:
            return SessionChanges()
        delivered = self.projected_text(released)
        found = dict.fromkeys((d, by) for target, d, by in self._uses if target in delivered)
        if not found:
            return SessionChanges()
        with self.session._hold():
            self.session._admit_execution()
            return self.session._accept(list(found))


@dataclass(repr=False)
class _ProjectionScope:
    """A copied async context can outlive a call. Release its binding when collection ends."""

    active: _Projection | None


_projection: ContextVar[_ProjectionScope | None] = ContextVar("_projection", default=None)


def _current_projection() -> _Projection | None:
    scope = _projection.get()
    return scope.active if scope is not None else None


def _accept_decisions(result: ProtectionResult, session: Session) -> SessionChanges:
    """Stock routes keep only decisions emitted with protected final text.
    Low-level protection accepts decisions from successful operations with available output. A
    cancelled or inconsistent invocation accepts nothing. Order: target, then operation, then the emitted tuple.

    A target without an available output hands the caller nothing, so its decisions are not kept: an assignment
    reaches the Session only when a returned output depends on it. A target that depends on a decision another
    target emitted emits the same decision again; a decision equal to one already read in this invocation is
    read once.

    A target that entered a repair round (iteration 1 or later) of any Repair contributes no decisions, from any
    step: which candidate a decision is about is not known, so its substitutes are decided again on a later call.
    """
    projection = _current_projection()
    flat = False
    if projection is not None and projection.graph is result.prepared.graph:
        projection.capture(result, session)
        flat = projection.flat
        if not flat:
            return SessionChanges()
    if result.state.cancelled or not result.consistent:
        return SessionChanges()
    uses = _decision_uses(result, projected=flat)
    return session._accept(list(dict.fromkeys((d, by) for _, d, by in uses)))


def _decision_uses(result: ProtectionResult, *, projected: bool = False) -> Generator[tuple[Datum, Decision, str]]:
    """Ordered eligible uses before deduplication. Stock projections require a
    protected candidate and the decisions emitted alongside that final text."""
    p = result.prepared
    decision_outputs = [
        [output for output, name in node.outputs.items() if name == DECISIONS.name] for node in p.plan.nodes
    ]
    for u in _acceptance_order(p.graph):
        row = result.state.rows[u]
        outcome = result.outcomes[u]
        if not outcome.available or (projected and not outcome.protected):
            continue
        if any(r.rounds and row.status[r.rounds[0]] not in _NOT_ENTERED for r in p._repairs):
            continue
        final = _final_candidate(p, row) if projected else None
        for i in sorted(row.outputs):
            if projected and (not isinstance(final, NodeText) or final.node != i):
                continue
            for output in decision_outputs[i]:
                for decision in row.outputs[i][output]:
                    yield p.graph.targets[u], decision, p.names[i]


def _mention_review(p: PreparedProtection) -> KReview:
    """Check produced mentions at acceptance: each publication's are valid for their target, and the publication
    as a whole fits what remains of ``max_mentions`` after the declared and earlier accepted mentions."""
    room = p.limits.max_mentions - len(p.graph.mentions)
    mention_outputs = [
        [output for output, name in node.outputs.items() if name == MENTIONS.kind.name] for node in p.plan.nodes
    ]

    def review(index: int, published: list[tuple[int, dict[str, Any]]]) -> dict[int, str]:
        nonlocal room
        failed: dict[int, str] = {}
        count = 0
        for unit, outputs in published:
            target = p.graph.targets[unit]
            for output in mention_outputs[index]:
                if problem := mention_problem(outputs[output], target):
                    failed[unit] = problem
                    break
                outputs[output] = rebound(outputs[output], target)
                count += len(outputs[output])
        if count > room:  # every target of an over-limit publication fails
            return {unit: failed.get(unit, "over_limit") for unit, _ in published}
        room -= count
        return failed

    return review


def _bind(g: ProtectionGraph, limits: Limits, cancelled: Any) -> tuple[list[Retrieval], dict[str, tuple | None]]:
    """Initial context binding: one retrieval per declared source; no truncation, no silent empty context."""
    retrievals: list[Retrieval] = []
    bound: dict[str, tuple | None] = {}
    static = (_static_text(i) for cs in g.context for i in cs.items if not isinstance(i, ContextSource))
    # retrieved bytes count on top of the static context, measured only under a ceiling as at admission
    total_bytes = sum(map(utf8_size, static)) if limits.max_context_bytes is not None else 0
    for src in dict.fromkeys(i for cs in g.context for i in cs.items if isinstance(i, ContextSource)):
        if cancelled():
            retrievals.append(Retrieval(src.name, "not_started", src.max_items, None, None))
            bound[src.name] = None
            continue
        status, items, found = "ok", [], kind(src.kind.name)
        try:
            items = list(islice(iter(src.provider()), src.max_items + 1))
        except Exception:
            status = "failed"
        sizes = None
        try:  # a copy, check or measure that rejects or raises on an item makes it invalid
            if status == "ok" and found.copy:  # the kind's copy is what is checked, measured and bound
                items = [found.copy(t) for t in items]
            if status == "ok" and not all(map(found.check, items)):
                status = "invalid_item"
            sizes = [found.measure(t) for t in items] if status == "ok" and found.measure else None
        except Exception:
            status = "invalid_item"
        if sizes is not None and None in sizes:
            status, sizes = "invalid_item", None
        size = sum(n or 0 for n in sizes) if sizes is not None else None
        if status == "ok" and len(items) > src.max_items:
            status = "overflow"  # one over closes as overflow, never truncated
        ceiling = src.max_bytes
        if status == "ok" and ceiling is not None and size is not None and size > ceiling:
            status = "over_byte_ceiling"
        total_bytes += size or 0
        if status == "ok" and limits.max_context_bytes is not None and total_bytes > limits.max_context_bytes:
            status = "over_byte_ceiling"
        observed = len(items) if status != "failed" else None
        retrievals.append(Retrieval(src.name, status, src.max_items, observed, size))
        bound[src.name] = (
            tuple(ContextItem(src.name, i, t, src.kind) for i, t in enumerate(items)) if status == "ok" else None
        )
    return retrievals, bound
