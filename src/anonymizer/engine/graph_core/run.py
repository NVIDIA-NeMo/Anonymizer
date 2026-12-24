# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Context binding, mention review and Session decisions."""

from __future__ import annotations

from itertools import islice
from typing import Any

from anonymizer.engine.graph_core.admission import PreparedProtection, _static_text
from anonymizer.engine.graph_core.evidence import _NOT_ENTERED
from anonymizer.engine.graph_core.kernel import KReview, KState
from anonymizer.engine.graph_core.ports import MENTIONS
from anonymizer.engine.graph_core.public_kernel import kind
from anonymizer.engine.graph_core.result import ContextItem, Retrieval
from anonymizer.engine.graph_core.session import DECISIONS, Decision, Session, SessionChanges
from anonymizer.engine.graph_core.steps import Limits
from anonymizer.engine.graph_core.values import (
    ContextSource,
    ProtectionGraph,
    mention_problem,
    rebound,
    utf8_size,
)


def _acceptance_order(graph: ProtectionGraph) -> range:
    """The target order in which decisions are accepted; the first fixes a new slot."""
    return range(len(graph.targets))


def _accept_decisions(p: PreparedProtection, state: KState, consistent: bool, session: Session) -> SessionChanges:
    """Accept the ``decisions`` outputs of every succeeded operation, whatever the release; a cancelled or
    inconsistent invocation accepts nothing. Order: target, then operation, then the emitted tuple.

    A target that entered a repair round (iteration 1 or later) of any Repair contributes no decisions, from any
    step: which candidate a decision is about is not known, so its substitutes are decided again on a later call.
    """
    if state.cancelled or not consistent:
        return SessionChanges()
    decision_outputs = [
        [output for output, name in node.outputs.items() if name == DECISIONS.name] for node in p.plan.nodes
    ]
    found: list[tuple[Decision, str]] = []
    for u in _acceptance_order(p.graph):
        row = state.rows[u]
        if any(r.rounds and row.status[r.rounds[0]] not in _NOT_ENTERED for r in p._repairs):
            continue
        outputs = row.outputs
        for i in sorted(outputs):
            found += [(d, p.names[i]) for output in decision_outputs[i] for d in outputs[i][output]]
    return session._accept(found)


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
