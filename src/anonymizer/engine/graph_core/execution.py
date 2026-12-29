# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Admission and execution over the graph kernel."""

from __future__ import annotations

import contextlib
import secrets
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from anonymizer.engine.graph_core.admission import _SEAL_KEY as _SEAL_KEY
from anonymizer.engine.graph_core.admission import SEEDS as SEEDS
from anonymizer.engine.graph_core.admission import Count as Count
from anonymizer.engine.graph_core.admission import ExhaustedCounts as ExhaustedCounts
from anonymizer.engine.graph_core.admission import InspectionSummary as InspectionSummary
from anonymizer.engine.graph_core.admission import IterationCounts as IterationCounts
from anonymizer.engine.graph_core.admission import ObservedCounts as ObservedCounts
from anonymizer.engine.graph_core.admission import (
    PreparedProtection,
    _admit,
    _counts,
    _prepare,
    _seal,
    _session_mode,
    _static_text,
)
from anonymizer.engine.graph_core.admission import QualificationCounts as QualificationCounts
from anonymizer.engine.graph_core.admission import ReasonCounts as ReasonCounts
from anonymizer.engine.graph_core.admission import TerminalCounts as TerminalCounts
from anonymizer.engine.graph_core.admission import _context_kind as _context_kind
from anonymizer.engine.graph_core.admission import _planned as _planned
from anonymizer.engine.graph_core.evidence import _NO_CANDIDATE_SEEDS as _NO_CANDIDATE_SEEDS
from anonymizer.engine.graph_core.evidence import _NOT_ENTERED as _NOT_ENTERED
from anonymizer.engine.graph_core.evidence import SOURCE_TEXT as SOURCE_TEXT
from anonymizer.engine.graph_core.evidence import Candidate as Candidate
from anonymizer.engine.graph_core.evidence import NodeText as NodeText
from anonymizer.engine.graph_core.evidence import SourceText as SourceText
from anonymizer.engine.graph_core.evidence import _covering as _covering
from anonymizer.engine.graph_core.evidence import _covers as _covers
from anonymizer.engine.graph_core.evidence import _derives as _derives
from anonymizer.engine.graph_core.evidence import _final_candidate as _final_candidate
from anonymizer.engine.graph_core.evidence import _reached as _reached
from anonymizer.engine.graph_core.evidence import _versions as _versions
from anonymizer.engine.graph_core.kernel import (
    KCancelRequested,
    KClosed,
    apply,
    current_token,
    execute,
    initial_state,
    run_in_frame,
)
from anonymizer.engine.graph_core.lowering import LoweredNode as LoweredNode
from anonymizer.engine.graph_core.lowering import _Arms as _Arms
from anonymizer.engine.graph_core.lowering import _arms as _arms
from anonymizer.engine.graph_core.lowering import _Declared as _Declared
from anonymizer.engine.graph_core.lowering import _declared as _declared
from anonymizer.engine.graph_core.lowering import _Flattened as _Flattened
from anonymizer.engine.graph_core.lowering import _lower as _lower
from anonymizer.engine.graph_core.lowering import _lower_repair as _lower_repair
from anonymizer.engine.graph_core.lowering import _Lowered as _Lowered
from anonymizer.engine.graph_core.lowering import _operations
from anonymizer.engine.graph_core.lowering import _RepairRecord as _RepairRecord
from anonymizer.engine.graph_core.lowering import _size as _size
from anonymizer.engine.graph_core.public_kernel import CancelToken, GraphRejection
from anonymizer.engine.graph_core.release import _reconcile
from anonymizer.engine.graph_core.release import _Verdict as _Verdict
from anonymizer.engine.graph_core.release import qualify as qualify
from anonymizer.engine.graph_core.release import release as release
from anonymizer.engine.graph_core.result import Advisory as Advisory
from anonymizer.engine.graph_core.result import AdvisoryStatus as AdvisoryStatus
from anonymizer.engine.graph_core.result import Attempt as Attempt
from anonymizer.engine.graph_core.result import AttemptStatus as AttemptStatus
from anonymizer.engine.graph_core.result import ContextItem, ProtectionResult
from anonymizer.engine.graph_core.result import Qualification as Qualification
from anonymizer.engine.graph_core.result import Reason as Reason
from anonymizer.engine.graph_core.result import Retrieval as Retrieval
from anonymizer.engine.graph_core.result import TargetOutcome as TargetOutcome
from anonymizer.engine.graph_core.result import Terminal as Terminal
from anonymizer.engine.graph_core.run import _accept_decisions, _bind, _mention_review
from anonymizer.engine.graph_core.run import _acceptance_order as _acceptance_order
from anonymizer.engine.graph_core.run import _decision_uses as _decision_uses
from anonymizer.engine.graph_core.run import _Projection as _Projection
from anonymizer.engine.graph_core.run import _projection as _projection
from anonymizer.engine.graph_core.session import Session
from anonymizer.engine.graph_core.steps import Limits, Operation, Workflow
from anonymizer.engine.graph_core.values import TEXT_KIND, ContextSource, Datum, ProtectionGraph, _reject_bare_string
from anonymizer.engine.graph_core.verdicts import Assessor, _assessing
from anonymizer.engine.graph_core.verdicts import _fresh as _fresh


def frame_limits(graph: ProtectionGraph, workflow: Workflow, *, max_mentions: int | None = None) -> Limits:
    """Size the stock frame workflows for the declared operations and the supplied input.

    Detection can publish at most one non-overlapping mention per source character. A judge-only
    workflow can supply zero. These workflows take no external context.
    """
    return Limits(
        max_operations=_size(workflow.steps),
        max_targets=len(graph.targets),
        max_mentions=sum(len(d.text) for d in graph.targets) if max_mentions is None else max_mentions,
        max_context_items=0,
    )


def prepare(
    graph: ProtectionGraph,
    workflow: Workflow,
    *,
    limits: Limits | None = None,
    capabilities: tuple[str, ...] | None = None,
    request_budget: int | None = None,
    session: Session | None = None,
    partial_release: bool = False,
) -> PreparedProtection:
    """Validate everything before effects and compile an immutable plan. No callback runs here.

    ``capabilities`` names the operation implementations admitted for this invocation (default: the workflow's);
    ``request_budget`` rejects the workflow here when its planned external-request count is unknown, opaque or
    above the budget; it is not enforced while the workflow runs. ``session`` is read for its mode only; the
    prepared value holds no live Session, and ``protect`` must get a Session of the same mode. A declared Record is
    released whole unless ``partial_release`` is true, which releases each member on its own checks.
    """
    if not isinstance(partial_release, bool):
        raise GraphRejection("invalid_partial_release")
    _reject_bare_string("capabilities", capabilities, "operation names")
    mode = _session_mode(session)
    if mode.identity_matching:
        raise GraphRejection("session_mode_unsupported")
    with _measure("graph_prepare", operation_count=None, target_count=len(graph.targets)) as m:
        prepared = _prepare(graph, workflow, limits, capabilities, request_budget, mode, partial_release)
        m["operation_count"] = len(prepared.names)
    return prepared


def protect(
    prepared: PreparedProtection, *, cancel: CancelToken | None = None, session: Session | None = None
) -> ProtectionResult:
    """Execute synchronously on the calling thread in a copy of the calling context.

    Callbacks and providers run on this thread. A raising callback closes its target as failed; nothing is raised.
    ``cancel`` stops new dispatches and retrievals; a frame nested in another inherits its
    cancellation.

    ``session`` (default: a fresh off/off Session private to the call) must have the mode ``prepare`` saw
    (``session_mismatch``) and no other execution may hold it (``session_busy``); both are checked before effects.
    """
    if not isinstance(prepared, PreparedProtection) or prepared.seal != _seal(prepared):
        raise GraphRejection("not_prepared")
    _admit(prepared.graph, _operations(prepared._nodes), prepared.limits, prepared.capabilities)
    if _session_mode(session) != prepared.session_mode:
        raise GraphRejection("session_mismatch")
    # Without a Session, a fresh private off/off one: nothing else can hold it, and it accepts nothing.
    session = Session() if session is None else session
    with session._hold():
        session._admit_execution()
        return run_in_frame(_protect, prepared, session, token=cancel)


def run_prepared(
    prepared: PreparedProtection,
    *,
    session: Session | None = None,
    tolerate: tuple[type[BaseException], ...] = (),
    on_empty: Sequence[Operation] = (),
) -> ProtectionResult:
    """Run a stock plan with the same execution and release as low-level protection.

    Frame adapters propagate body errors and may need an admitted phase to see an empty batch.
    Check the whole list before invoking any of those phases. A callback merely equal to a
    declared operation may have a different implementation.
    """
    empty = []
    if not prepared.graph.targets and on_empty:
        declared = iter(prepared._nodes)
        for op in on_empty:
            found = next((n for n in declared if n.op is op), None)
            if found is None:
                raise GraphRejection("capability_not_admitted", "empty phase")
            node = prepared.plan.nodes[found.index]
            if node.scope != "phase_scoped" or node.arms or node.choices or found.repair is not None:
                raise GraphRejection("capability_not_admitted", "empty phase")
            empty.append(node)
    result = protect(prepared, session=session)
    for node in empty:
        token = current_token()
        if result.state.cancelled or (token is not None and token.cancelled):
            apply(result.state, KCancelRequested())
            break
        node.impl(**{name: () for name in node.inputs})
        if token is not None and token.cancelled:
            apply(result.state, KCancelRequested())
            break
    for entry in result.state.entries:
        if (
            entry.error is not None
            and not prepared._nodes[entry.node].op.is_verifier
            and not isinstance(entry.error, tolerate)
        ):
            raise entry.error
    return result


def _measure(stage: str, **fields: Any) -> contextlib.AbstractContextManager[dict[str, Any]]:
    """A measurement stage when a measurement session can be active (its module is loaded), else a no-op."""
    if "anonymizer.measurement.session" not in sys.modules:
        return contextlib.nullcontext(fields)
    from anonymizer.measurement.recorders import stage_timer

    return stage_timer(stage, **fields)


def _protect(p: PreparedProtection, session: Session) -> ProtectionResult:
    # Stage sinks can raise or request cancellation, even after the last operation.
    # No assignment can outlive a call interrupted while recording its result.
    with _measure("graph_protect", **_counts(p)) as m:
        result = _execute_graph(p, session)
        m["terminal_counts"] = dict(Counter(o.terminal for o in result.outcomes))
    token = current_token()
    if token is not None and token.cancelled:
        apply(result.state, KCancelRequested())
    return replace(result, session_changes=_accept_decisions(result, session))


def _execute_graph(p: PreparedProtection, session: Session) -> ProtectionResult:
    token = current_token()
    cancelled = (lambda: token.cancelled) if token is not None else (lambda: False)
    g = p.graph
    retrievals, bound = _bind(g, p.limits, cancelled)
    mentions: dict[Datum, list] = {}
    for m in sorted(g.mentions, key=lambda m: m.span.start):
        mentions.setdefault(m.datum, []).append(m)
    view = session._view()
    identities: dict[Datum, list] = {}
    for i in sorted(g.identities, key=lambda i: (i.span.start, i.span.end)):
        identities.setdefault(i.target, []).append(i)
    scopes: dict[Datum, list] = {}
    for cs in g.context:
        scopes.setdefault(cs.target, []).extend(cs.items)
    seeds, closed = [], []
    for u, d in enumerate(g.targets):
        items: list[ContextItem] = []
        for item in scopes.get(d, ()):
            if isinstance(item, ContextSource):
                if bound.get(item.name) is None and not cancelled():
                    closed.append(u)
                items.extend(bound.get(item.name) or ())
            else:
                items.append(
                    ContextItem(
                        "datum" if isinstance(item, Datum) else "view", len(items), _static_text(item), TEXT_KIND
                    )
                )
        m = tuple(mentions.get(d, ()))
        seeds.append(
            {
                "text": d.text,
                "source": d.text,
                "mentions": m,
                "context": tuple(items),
                "target": d,
                "session": view,
                "identities": tuple(identities.get(d, ())),
                "record": g.record_of(d).ref,
                "assess": Assessor(d),
            }
        )
    state = initial_state(p.plan, seeds)
    for u in closed:
        apply(state, KClosed(u, "binding_failed"))
    run = secrets.token_hex(8)
    execute(_assessing(p, run), state, cancelled, _mention_review(p))
    with _measure("graph_reconcile", **_counts(p)) as m:
        result = _reconcile(p, state, tuple(retrievals), run)
        m["terminal_counts"] = dict(Counter(o.terminal for o in result.outcomes))
    return result
