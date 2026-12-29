# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import secrets
from collections import Counter
from dataclasses import dataclass, field, fields, replace
from typing import Any, TypeAlias

from anonymizer.engine.graph_core.evidence import NodeText, _covering, _versions
from anonymizer.engine.graph_core.kernel import (
    KPlan,
    compile_sequence,
)
from anonymizer.engine.graph_core.lowering import (
    LoweredNode,
    _declared,
    _Flattened,
    _lower,
    _Lowered,
    _operations,
    _RepairRecord,
)
from anonymizer.engine.graph_core.public_kernel import GraphRejection, kind
from anonymizer.engine.graph_core.session import DECISIONS, Session, SessionMode
from anonymizer.engine.graph_core.steps import _SEED_TABLE, CONTEXT, Limits, Workflow
from anonymizer.engine.graph_core.values import TEXT, ContextSource, ContextView, Datum, ProtectionGraph, utf8_size

SEEDS = {s.name: s.kind for s in _SEED_TABLE}

_SEAL_KEY = secrets.token_bytes(32)


@dataclass(frozen=True)
class Count:
    """A count that is known exactly, as an upper or lower bound, or explicitly unknown (never confused with 0)."""

    value: int | None
    bound: str = "exact"  # exact | upper | lower | unknown

    def __str__(self) -> str:
        return "unknown" if self.value is None else f"{self.bound} {self.value}"


@dataclass(frozen=True)
class PreparedProtection:
    """Immutable, process-local result of successful admission; the only value :func:`protect` accepts."""

    graph: ProtectionGraph = field(repr=False)
    workflow: Workflow = field(repr=False)
    limits: Limits
    plan: KPlan = field(repr=False)
    names: tuple[str, ...]
    planned_requests: Count
    covering_verifiers: frozenset[int]
    capabilities: frozenset[str] = frozenset()
    final_text: int | None = None
    seal: str = field(default="", repr=False)
    session_mode: SessionMode = SessionMode()
    partial_release: bool = False
    # Per node its iteration (0 outside a Repair, as in ``_nodes``); per Repair its record (_RepairRecord: name, bound,
    # bound nodes, start).
    _iterations: tuple[int, ...] = field(default=(), repr=False)
    _repairs: tuple[_RepairRecord, ...] = field(default=(), repr=False)
    # One LoweredNode per plan node, in node order.
    _nodes: tuple[LoweredNode, ...] = field(default=(), repr=False, compare=False)

    def summary(self) -> InspectionSummary:
        return InspectionSummary(self.names, len(self.graph.targets), self.planned_requests)

    def __reduce__(self) -> Any:
        raise TypeError("PreparedProtection is process-local and not serializable")


def _prepare(
    graph: ProtectionGraph,
    workflow: Workflow,
    limits: Limits | None,
    capabilities: tuple[str, ...] | None,
    request_budget: int | None,
    mode: SessionMode,
    partial_release: bool = False,
) -> PreparedProtection:
    limits = limits or Limits()
    # Pass 1, the declared tree without expansion.
    declared = _declared(workflow.steps)
    # A nested annotation keeps source text; releasing it as protected would drop that restriction. Any nested
    # release other than "protected" is refused, so a misspelled one cannot slip through.
    if workflow.release == "protected" and declared.annotates:
        raise GraphRejection("annotation_in_protected", workflow.name)
    # A nested workflow's requirements are requirements of the invocation.
    workflow = replace(workflow, requires=tuple(dict.fromkeys((*workflow.requires, *declared.requires))))
    # Counted from the declarations, so a Repair's bound is checked before it is expanded.
    if declared.size > limits.max_operations:
        raise GraphRejection("over_limit", "max_operations")
    # Pass 2, the expansion: the plan's items and a LoweredNode per node, with the names of ``Workflow.flatten``.
    # Lowering only builds them; it runs nothing and reads no callable.
    lowered = _Lowered()
    items = _lower(workflow.steps, "", lowered)
    lowered_nodes = tuple(lowered.nodes)
    ops = _operations(lowered_nodes)
    # A producer read selects an operation by its flattened name, so each name must be unique.
    if duplicates := [name for name, n in Counter(name for name, _ in ops).items() if n > 1]:
        raise GraphRejection("duplicate_operation_name", ", ".join(duplicates))
    admitted = frozenset(name for name, _ in ops) if capabilities is None else frozenset(capabilities)
    # A Repair's synthetic ``bound`` nodes run no caller code, so they need no capability. Their names come from
    # the Repair declarations, and no caller operation can take one (``duplicate_operation_name``).
    admitted |= {n.name for n in lowered_nodes if n.synthetic}
    _admit(graph, ops, limits, admitted)
    if mode.stable_replacements and not any(DECISIONS in op.outputs.values() for _, op in ops):
        raise GraphRejection("session_without_resolution")
    planned = _planned(ops, len(graph.targets))
    if request_budget is not None and (planned.value is None or planned.bound == "opaque"):
        raise GraphRejection("hard_budget_without_visibility")  # never downgraded to soft
    if request_budget is not None and planned.value is not None and planned.value > request_budget:
        raise GraphRejection("over_request_budget")
    plan = compile_sequence(items, {**SEEDS, "context": _context_kind(graph)})
    nodes = plan.nodes
    if tuple(n.name for n in nodes) != tuple(name for name, _ in ops):  # node indices align with ``nodes``
        raise RuntimeError("compiled nodes differ from the lowered nodes")
    finals = _versions(plan.exits["text"])
    final_nodes = sorted(c.node for c in finals if isinstance(c, NodeText))
    for i in final_nodes:
        if nodes[i].outputs["text"] != TEXT:
            raise GraphRejection("final_text_not_text", nodes[i].name)
    final_text = final_nodes[-1] if final_nodes else None
    by_final = _covering(ops, plan, finals)
    covering = frozenset().union(*by_final.values())
    # Every path's final candidate must be able to answer every requirement.
    answered = [{c for i in by_final[f] for c in ops[i][1].checks} for f in finals]
    if unanswered := [c for c in workflow.requires if any(c not in a for a in answered)]:
        # Evidence on earlier text is a diagnostic; a requirement only it answers could never be met.
        raise GraphRejection("required_check_not_final", ", ".join(unanswered))
    if planned.value is not None and any(n.choices for n in nodes):  # every arm counted: a worst case
        planned = Count(planned.value, "upper")
    if planned.bound == "opaque":
        planned = Count(None, "unknown")
    names = tuple(n for n, _ in ops)
    prepared = PreparedProtection(
        graph,
        workflow,
        limits,
        plan,
        names,
        planned,
        covering,
        admitted,
        final_text,
        session_mode=mode,
        _iterations=tuple(n.iteration for n in lowered_nodes),
        _repairs=tuple(lowered.repairs),
        _nodes=lowered_nodes,
        partial_release=partial_release,
    )
    return replace(prepared, seal=_seal(prepared))


def _seal(p: PreparedProtection) -> str:
    """A process-local digest of the identities of everything admission produced."""
    ids = repr(tuple(id(getattr(p, f.name)) for f in fields(p) if f.name != "seal"))
    return hashlib.blake2b(ids.encode(), key=_SEAL_KEY).hexdigest()


def _admit(graph: ProtectionGraph, ops: _Flattened, limits: Limits, admitted: frozenset[str]) -> None:
    """The limit and capability checks, run at preparation and again before execution."""
    if len(ops) > limits.max_operations:
        raise GraphRejection("over_limit", "max_operations")
    if len(graph.targets) > limits.max_targets:
        raise GraphRejection("over_limit", "max_targets")
    if len(graph.mentions) > limits.max_mentions:
        raise GraphRejection("over_limit", "max_mentions")
    if limits.max_text_bytes is not None and any(utf8_size(d.text) > limits.max_text_bytes for d in graph.targets):
        raise GraphRejection("over_byte_ceiling", "max_text_bytes")
    static = [_static_text(i) for cs in graph.context for i in cs.items if not isinstance(i, ContextSource)]
    sources = [i for cs in graph.context for i in cs.items if isinstance(i, ContextSource)]
    if len(static) + sum(s.max_items for s in sources) > limits.max_context_items:
        raise GraphRejection("over_limit", "max_context_items")
    if limits.max_context_bytes is not None and sum(map(utf8_size, static)) > limits.max_context_bytes:
        raise GraphRejection("over_byte_ceiling", "max_context_bytes")
    for src in sources:  # an unknown kind, or one without a measure under a byte ceiling, is unsupported
        ceiling = src.max_bytes is not None or limits.max_context_bytes is not None
        if kind(src.kind).measure is None and ceiling:
            raise GraphRejection("unsupported_context_kind", src.name)
    _context_kind(graph)
    if not ops or any(name not in admitted for name, _ in ops):
        raise GraphRejection("capability_not_admitted")


def _context_kind(graph: ProtectionGraph) -> str:
    """The ``context`` seed kind: ``context`` for text items, else the one structured kind every item has.

    A consumer reading ``context`` must declare this kind on that input, so a mismatch is rejected at compilation.
    """
    kinds = {i.kind if isinstance(i, ContextSource) else TEXT for cs in graph.context for i in cs.items} - {TEXT}
    if not kinds:
        return CONTEXT
    if len(kinds) > 1 or any(
        not isinstance(i, ContextSource) or i.kind == TEXT for cs in graph.context for i in cs.items
    ):
        raise GraphRejection("unsupported_context_kind", "mixed")
    return kinds.pop()


def _static_text(item: Datum | ContextView) -> str:
    return item.text if isinstance(item, Datum) else item.over.text[item.start : item.end]


def _planned(ops: _Flattened, targets: int) -> Count:
    bounds = {op.requests.bound for _, op in ops}
    if "opaque" in bounds:
        return Count(None, "opaque")
    if "unknown" in bounds:
        return Count(None, "unknown")
    per_target = sum((op.requests.count or 0) for _, op in ops if op.scope != "phase_scoped")
    total = per_target * targets + sum((op.requests.count or 0) for _, op in ops if op.scope == "phase_scoped")
    return Count(total, "upper" if "upper" in bounds else "exact")


# ---------------------------------------------------------------- results


TerminalCounts: TypeAlias = tuple[tuple[str, int], ...]
"""Targets per terminal (``success``, ``failed``, ``cancelled``, ``blocked``)."""

QualificationCounts: TypeAlias = tuple[tuple[str, int], ...]
"""Targets per qualification (``met``, ``not_met``, ``not_assessed``)."""

ReasonCounts: TypeAlias = tuple[tuple[str, int], ...]
"""Targets per last reason code."""

ObservedCounts: TypeAlias = tuple[tuple[str, Count], ...]
"""Observed counts per accounting line: ``binding``, ``correction``, ``retry``, ``total``, ``requests``."""

IterationCounts: TypeAlias = tuple[tuple[str, int], ...]
"""Targets per ``"<repair>=<last iteration reached>"``, for each Repair a target entered."""

ExhaustedCounts: TypeAlias = tuple[tuple[str, int], ...]
"""Targets per Repair name whose every allowed repair the target used."""


@dataclass(frozen=True)
class InspectionSummary:
    """Bounded, content-free summary: structure, counts and reason codes only."""

    operations: tuple[str, ...]
    targets: int
    planned_requests: Count
    terminals: TerminalCounts | None = None
    qualifications: QualificationCounts | None = None
    reasons: ReasonCounts = ()
    observed: ObservedCounts = ()
    protected: int | None = None
    consistent: bool | None = None
    budget: str | None = None  # exceeded | within | unknown: observed requests against planned_requests
    iterations: IterationCounts = ()
    exhausted: ExhaustedCounts = ()

    def render(self) -> str:
        ops = ", ".join(name[:64] for name in self.operations)
        lines = [
            f"workflow: {len(self.operations)} operations [{ops}]; targets: {self.targets}",
            f"planned external requests: {self.planned_requests}",
        ]
        if self.terminals is None:
            lines.append("terminals: none (not executed)")
        else:
            fmt = lambda pairs: ", ".join(f"{a}={b}" for a, b in pairs) or "-"
            lines += [
                f"terminals: {fmt(self.terminals)}; qualification: {fmt(self.qualifications or ())}",
                f"reasons: {fmt(self.reasons)}; protected: {self.protected}; consistent: {self.consistent}",
                f"observed: {fmt(self.observed)}; budget: {self.budget}",
            ]
            if self.iterations:
                lines.append(f"repair iterations: {fmt(self.iterations)}; exhausted: {fmt(self.exhausted)}")
        return "\n".join(lines)


def _session_mode(session: Session | None) -> SessionMode:
    if session is not None and not isinstance(session, Session):
        raise GraphRejection("not_a_session")
    return SessionMode() if session is None else session.mode


def _counts(p: PreparedProtection) -> dict[str, int]:
    """The content-free sizes a boundary measurement carries."""
    return {"operation_count": len(p.names), "target_count": len(p.graph.targets)}
