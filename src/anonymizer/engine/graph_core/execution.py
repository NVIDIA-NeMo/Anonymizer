# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Admission, synchronous execution, qualification and inspection over the domain-free kernel.

Anonymizer owns identity, accounting and qualification here; the kernel owns topology and readiness.
"""

from __future__ import annotations

import contextlib
import hashlib
import secrets
import sys
from collections import Counter
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from functools import cached_property
from itertools import islice
from typing import Any, Literal, NamedTuple, SupportsIndex, TypeAlias, cast, overload

from anonymizer.engine.graph_core.authoring import (
    _SEED_TABLE,
    CONTEXT,
    MENTIONS,
    TEXT,
    Assessment,
    Assessor,
    Branch,
    ContextSource,
    ContextView,
    Datum,
    Limits,
    Operation,
    ProtectionGraph,
    Repair,
    Workflow,
    _reject_bare_string,
    mention_problem,
    rebound,
    utf8_size,
)
from anonymizer.engine.graph_core.kernel import (
    KBranch,
    KChoice,
    KClosed,
    KEntry,
    KNode,
    KPlan,
    KReview,
    KRow,
    KScope,
    KSource,
    KState,
    KStatus,
    apply,
    compile_sequence,
    current_token,
    execute,
    initial_state,
    resolve,
    run_in_frame,
    unit_terminal,
)
from anonymizer.engine.graph_core.outcomes import OutcomeErrorHandler, OutcomeLinks, OutcomeRun, link_outcomes
from anonymizer.engine.graph_core.public_kernel import CancelToken, GraphRejection, kind
from anonymizer.engine.graph_core.session import DECISIONS, Decision, Session, SessionChanges, SessionMode

Terminal = Literal["success", "failed", "cancelled", "blocked"]
Qualification = Literal["met", "not_met", "not_assessed"]
AttemptStatus = Literal["running", "succeeded", "failed", "blocked", "cancelled"]
AdvisoryStatus = Literal["passed", "failed", "could_not_assess", "scored", "not_applicable"]


_Flattened: TypeAlias = tuple[tuple[str, Operation], ...]
"""A workflow's operations as ``Workflow.flatten`` gives them: ``(flattened name, operation)`` in node order."""
_Arms: TypeAlias = tuple[tuple[str, Workflow], ...]
"""A Branch's arms as stored: ``(arm key, workflow)`` in declared order."""


class _RepairRecord(NamedTuple):
    """One lowered Repair: its full name, its bound, the node of each iteration's ``bound`` (iterations 1 and later)
    and round 0's first node (dispatched only for a target that enters the loop)."""

    name: str
    max_iterations: int
    bounds: tuple[int, ...]
    start: int


@dataclass(frozen=True)
class LoweredNode:
    """One node of the lowered plan, at its index in ``plan.nodes``: what admission, the result accessors and
    reconciliation read per node, recorded once by lowering instead of in parallel tuples."""

    index: int
    name: str  # the flattened name, as in ``Workflow.flatten``
    op: Operation
    iteration: int = 0  # the Repair iteration; 0 outside a Repair
    repair: str | None = None  # the full name of the innermost enclosing Repair
    synthetic: bool = False  # a Repair's ``bound`` node: runs no caller code, so it needs no capability


@dataclass(frozen=True)
class NodeText:
    """The ``text`` output of plan node ``node``: a candidate version."""

    node: int


@dataclass(frozen=True)
class SourceText:
    """The target's source text: the candidate version before any text operation, and seed evidence's subject."""


SOURCE_TEXT = SourceText()
Candidate: TypeAlias = NodeText | SourceText
"""A candidate version, the value evidence is about and a path's final text; None where no arm is selected."""

SEEDS = {s.name: s.kind for s in _SEED_TABLE}
_NO_CANDIDATE_SEEDS = frozenset(s.name for s in _SEED_TABLE if not s.about_source)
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
    _outcomes: OutcomeLinks | None = field(default=None, repr=False, compare=False)

    def summary(self) -> InspectionSummary:
        return InspectionSummary(self.names, len(self.graph.targets), self.planned_requests)

    def __reduce__(self) -> Any:
        raise TypeError("PreparedProtection is process-local and not serializable")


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
        _outcomes=link_outcomes(ops, plan, frozenset(n.index for n in lowered_nodes if n.repair is not None)),
        partial_release=partial_release,
    )
    return replace(prepared, seal=_seal(prepared))


def _arms(b: Branch) -> _Arms:
    return cast(_Arms, b.arms)


@dataclass
class _Lowered:
    """What lowering records beside the kernel items: a ``LoweredNode`` per node, and per Repair its record."""

    nodes: list[LoweredNode] = field(default_factory=list)
    repairs: list[_RepairRecord] = field(default_factory=list)

    def node(
        self, name: str, op: Operation, iteration: int, repair: str | None, synthetic: bool = False, **kw: Any
    ) -> KNode:
        self.nodes.append(LoweredNode(len(self.nodes), name, op, iteration, repair, synthetic))
        return KNode(name, op.inputs, op.outputs, op.fn, op.scope, **kw)


class _Declared(NamedTuple):
    """What the declared tree says before expansion."""

    size: int  # the number of operations it flattens to
    requires: tuple[str, ...]  # nested workflows' requirements, in declared order, each nested after its outer
    annotates: bool  # some nested workflow's release is not "protected"


def _declared(steps: tuple[Operation | Workflow | Branch | Repair, ...]) -> _Declared:
    """One walk of the declared steps, expanding nothing."""
    size, requires, annotates = 0, list[str](), False
    for step in steps:
        if isinstance(step, Workflow):
            nested: tuple[Workflow, ...] = (step,)
        elif isinstance(step, Branch):
            nested = tuple(arm for _, arm in _arms(step))
        elif isinstance(step, Repair):
            nested = (step.body, *((step.evaluate,) if isinstance(step.evaluate, Workflow) else ()))
        else:
            size += 1
            continue
        inner = [_declared(w.steps) for w in nested]
        for w, d in zip(nested, inner):
            requires += (*w.requires, *d.requires)
            annotates = annotates or w.release != "protected" or d.annotates
        if isinstance(step, Repair):
            ev = inner[1].size if len(inner) > 1 else 1
            # per repair: bound, body, evaluate and the previous round's decide
            size += ev + step.max_iterations * (1 + inner[0].size + ev + 1)
        else:
            size += (1 if isinstance(step, Branch) else 0) + sum(d.size for d in inner)
    return _Declared(size, tuple(requires), annotates)


def _size(steps: tuple[Operation | Workflow | Branch | Repair, ...]) -> int:
    """The number of operations ``steps`` flattens to, without expanding anything."""
    return _declared(steps).size


def _operations(nodes: tuple[LoweredNode, ...]) -> _Flattened:
    """``(name, operation)`` per node, as ``Workflow.flatten`` gives them."""
    return tuple((n.name, n.op) for n in nodes)


def _lower(
    steps: tuple[Operation | Workflow | Branch | Repair, ...],
    prefix: str,
    acc: _Lowered,
    iteration: int = 0,
    repair: str | None = None,
) -> tuple[KNode | KBranch | KScope, ...]:
    """Kernel items in the order and with the names of ``Workflow.flatten``."""
    out: list[KNode | KBranch | KScope] = []
    for step in steps:
        if isinstance(step, Workflow):
            out.extend(_lower(step.steps, f"{prefix}{step.name}/", acc, iteration, repair))
        elif isinstance(step, Branch):
            select = acc.node(f"{prefix}{step.name}/{step.select.name}", step.select, iteration, repair)
            arms = tuple(
                (key, _lower(arm.steps, f"{prefix}{step.name}/{key}/", acc, iteration, repair))
                for key, arm in _arms(step)
            )
            out.append(KBranch(select, arms, step.outputs))
        elif isinstance(step, Repair):
            out.extend(_lower_repair(step, prefix, acc))
        else:
            out.append(acc.node(f"{prefix}{step.name}", step, iteration, repair))
    return tuple(out)


def _lower_repair(r: Repair, prefix: str, acc: _Lowered) -> list[KNode | KBranch | KScope]:
    """One round per iteration; each round but the last ends in a branch on ``decide``: ``pass`` (empty) or
    ``repair`` (the next round). ``text`` and ``findings`` leave each branch, and the whole loop is one scope, so
    nothing else any round produces (round 0 included) is bound after it."""
    bounds: list[int] = []
    name = f"{prefix}{r.name}"

    def round_(i: int) -> list[KNode | KBranch | KScope]:
        at = f"{prefix}{r.name}/{i}/"
        items: list[KNode | KBranch | KScope] = []
        if i:
            bounds.append(len(acc.nodes))
            items.append(acc.node(f"{at}bound", r.bound(i), i, name, synthetic=True))
            items.extend(_lower(r.body.steps, at, acc, i, name))
        if isinstance(r.evaluate, Workflow):
            items.extend(_lower(r.evaluate.steps, at, acc, i, name))
        else:
            items.append(acc.node(f"{at}{r.evaluate.name}", r.evaluate, i, name))
        if i < r.max_iterations:
            decide = acc.node(f"{at}{r.decide.name}", r.decide, i, name)
            arms = (("pass", ()), ("repair", tuple(round_(i + 1))))
            items.append(KBranch(decide, arms, ("text", r.findings)))
        return items

    start = len(acc.nodes)  # round 0's first node: dispatched only for a target that enters the loop
    items = round_(0)
    acc.repairs.append(_RepairRecord(name, r.max_iterations, tuple(bounds), start))
    return [KScope(tuple(items), ("text", r.findings))]


def _versions(source: KSource | KChoice, memo: dict[int, frozenset[Candidate]] | None = None) -> frozenset[Candidate]:
    """The candidates a bound input can read on some path (a seed reads the source text).

    Memoized by ``id`` of each ``KChoice``: arms that all leave an output alone share one alternative, so sequential
    branches form a DAG whose paths double per branch. Not by value: a ``KChoice``'s own hash walks the same DAG."""
    if not isinstance(source, KChoice):
        return frozenset({SOURCE_TEXT if source.node is None else NodeText(source.node)})
    memo = {} if memo is None else memo
    if id(source) not in memo:
        memo[id(source)] = frozenset().union(*(_versions(alt, memo) for _, _, alt in source.alternatives))
    return memo[id(source)]


def _covering(ops: _Flattened, plan: KPlan, finals: frozenset[Candidate]) -> dict[Candidate, frozenset[int]]:
    """Per final candidate, the verifiers whose every declared subject derives from it on some path, by
    :func:`_derives` in its admission mode; rejects a verifier subject that is invalid or about no candidate."""
    covering: dict[Candidate, set[int]] = {f: set() for f in finals}
    memo: dict[Hashable, frozenset[Candidate]] = {}

    for i, (name, op) in enumerate(ops):
        read = {input_name: _derives(plan, source, memo) for input_name, source in plan.sources[i].items()}
        if op.subject and not op.is_verifier:
            raise GraphRejection("verifier_subject_invalid", f"{name}: not a verifier")
        if op.is_verifier and op.checks and not op.subject:
            raise GraphRejection("verifier_subject_invalid", f"{name}: undeclared")
        for input_name in op.subject:
            if input_name not in read:
                raise GraphRejection("verifier_subject_invalid", f"{name}.{input_name}: not an input")
            if not read[input_name]:
                raise GraphRejection("verifier_subject_invalid", f"{name}.{input_name}: about no candidate")
        for f in finals:
            if op.subject and all(f in read[input_name] for input_name in op.subject):
                covering[f].add(i)
    return {f: frozenset(v) for f, v in covering.items()}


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


@dataclass(frozen=True)
class ContextItem:
    """One bound context artifact, attributable to its source; ``text`` holds a value of kind ``kind``."""

    source: str
    index: int
    text: Any = field(repr=False)
    kind: str = TEXT


@dataclass(frozen=True)
class Retrieval:
    """Binding accounting for one source, separate from execution attempts."""

    source: str
    status: Literal["ok", "failed", "overflow", "over_byte_ceiling", "invalid_item", "not_started"]
    declared_max_items: int
    observed_items: int | None
    observed_bytes: int | None


@dataclass(frozen=True)
class Attempt:
    """The public view of a kernel :class:`~anonymizer.engine.graph_core.kernel.KEntry`: one per actual dispatch, by
    target and operation name rather than unit and node index."""

    target: Datum
    operation: str
    status: AttemptStatus
    reason: str = ""
    ref: str = ""
    iteration: int = 0  # the Repair iteration the operation ran in; 0 outside a Repair


@dataclass(frozen=True)
class Reason:
    """Why a target did not qualify or release: a code, the check and verifier it concerns, and the verifier's
    stated cause when it could not assess. Fields hold codes and declared names, never exception text."""

    code: str
    check: str = ""
    verifier: str = ""
    cause: str = ""


@dataclass(frozen=True)
class Advisory:
    """A check the workflow does not require, as a final-text verifier assessed it: ``passed``, ``failed`` or
    ``could_not_assess``; ``cause`` is the verifier's stated cause for ``failed`` and ``could_not_assess``. It never
    changes qualification or release. Fields hold codes and declared names, never record text.

    The kernel emits only those three. The ``Anonymizer`` facade also reports ``evaluate()`` judges as advisories
    and adds ``scored`` (an ungraded judge returned scores) and ``not_applicable`` (the judge skips such rows by
    design)."""

    check: str
    verifier: str
    status: AdvisoryStatus
    cause: str = ""


@dataclass(frozen=True)
class TargetOutcome:
    """Execution terminal, criteria satisfaction and output availability, kept separate.

    ``reason`` is the code of the last of ``reasons``. ``error`` is the exception that failed the target, for
    re-raising; it is never rendered. ``withheld_by`` names the targets whose withholding withheld this one.
    """

    terminal: Terminal
    qualification: Qualification
    available: bool
    protected: bool
    reasons: tuple[Reason, ...] = ()
    error: BaseException | None = field(default=None, repr=False, compare=False)
    withheld_by: tuple[Datum, ...] = ()
    advisories: tuple[Advisory, ...] = ()

    @property
    def reason(self) -> str:
        return self.reasons[-1].code if self.reasons else ""


# The count shapes on InspectionSummary: plain tuples of (key, value) pairs, sorted by key except ObservedCounts,
# which keeps its fixed line order; the aliases name the key.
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


@dataclass(frozen=True)
class ProtectionResult:
    """Reconciled result of one invocation: per-target outcomes and the run state the accessors below read."""

    prepared: PreparedProtection = field(repr=False)
    state: KState = field(repr=False)
    retrievals: tuple[Retrieval, ...]
    outcomes: tuple[TargetOutcome, ...]
    consistent: bool
    session_changes: SessionChanges = SessionChanges()

    @property
    def targets(self) -> tuple[Datum, ...]:
        return self.prepared.graph.targets

    def outcome(self, target: Datum) -> TargetOutcome:
        return self.outcomes[self._index(target)]

    def value(self, target: Datum, io: str = "text", producer: str | None = None) -> Any:
        """Explicit read of an operation output: the latest value of ``io`` for ``target`` from any operation,
        or from the operation named ``producer`` only; None if never produced."""
        outputs = self.state.rows[self._index(target)].outputs
        if producer is not None:
            names = self.prepared.names
            return outputs.get(names.index(producer), {}).get(io) if producer in names else None
        found = [out[io] for _, out in sorted(outputs.items()) if io in out]
        return found[-1] if found else None

    def content(self) -> tuple[tuple[Datum, str | None], ...]:
        """Content projection: each target with the last text operation's output (not a Protected claim)."""
        return tuple((d, self._final(d) if o.available else None) for d, o in zip(self.targets, self.outcomes))

    def compose(self, parts: Sequence[Datum]) -> str:
        """Caller-authored composition: the candidate texts of ``parts`` in the caller's order, any subset.

        A listed part that did not succeed with an available candidate is rejected as ``unavailable_input``, never
        dropped.
        """
        return "".join(self._available(d) for d in parts)

    def reconstruct(self, parts: Sequence[Datum], source: Mapping[Datum, int]) -> str:
        """Source reconstruction: the candidate texts of ``parts`` in the order of their ``source`` positions.

        Every part must be in ``source`` (``not_in_source``), at most one part may take a position
        (``conflicting_position``) and every position in ``source`` must be taken (``missing_source_part``).
        """
        taken: dict[int, Datum] = {}
        for d in parts:
            if d not in source:
                raise GraphRejection("not_in_source")
            if taken.setdefault(source[d], d) != d:  # equal datums are one part, whatever the object
                raise GraphRejection("conflicting_position", str(source[d]))
        if missing := set(source.values()) - set(taken):
            raise GraphRejection("missing_source_part", str(min(missing)))
        return self.compose([taken[i] for i in sorted(taken)])

    def assemble_regions(self, source: str, regions: Sequence[tuple[int, int, Datum]]) -> str:
        """Region assembly: ``source`` with each ``(start, end, target)`` range replaced by that target's candidate.

        Ranges index the original ``source`` whatever the replacement lengths; text outside them is kept. A range
        outside ``source`` or with a bound that is not an integer (``region_out_of_bounds``, checked for every range
        first), or one that the range before it does not precede (``overlapping_region``), is rejected, and a target
        without an available candidate is ``unavailable_input``, never filled with source text. An empty range may
        touch another or share its point with one; ranges sorted equal keep the order given. This is the rule of
        ``anonymizer.engine.edits``, written here because the graph package imports nothing outside itself.
        """
        regions = tuple(regions)  # read once: an iterator would be spent by the bounds check
        for start, end, _ in regions:
            if any(isinstance(b, bool) or not isinstance(b, SupportsIndex) for b in (start, end)):
                raise GraphRejection("region_out_of_bounds", f"{start}:{end}")
        out, at = [], 0
        for start, end, d in sorted(regions, key=lambda r: (r[0], r[1])):
            if not 0 <= start <= end <= len(source):
                raise GraphRejection("region_out_of_bounds", f"{start}:{end}")
            if start < at:
                raise GraphRejection("overlapping_region", f"{start}:{end}")
            out += [source[at:start], d]
            at = end
        return "".join(x if isinstance(x, str) else self._available(x) for x in [*out, source[at:]])

    def _available(self, target: Datum) -> str:
        o = self.outcome(target)
        if o.terminal != "success" or not o.available:
            raise GraphRejection("unavailable_input", o.reason or o.terminal)
        return self._final(target)

    @property
    def protected(self) -> dict[Datum, str]:
        """Only qualified, releasable output."""
        return {d: self._final(d) for d, o in zip(self.targets, self.outcomes) if o.protected}

    def producer(self, target: Datum, io: str = "text") -> str | None:
        """The operation whose ``io`` output a later reader of ``io`` gets for ``target`` after the last
        operation, following the arms its branches selected; None for a seed value or an unselected path."""
        bound = self.prepared.plan.exits.get(io)
        source = None if bound is None else resolve(self.state.rows[self._index(target)], bound)
        return None if source is None or source.node is None else self.prepared.names[source.node]

    def selections(self, target: Datum) -> dict[str, str]:
        """The arm each branch selector chose for ``target``, by the selector's operation name."""
        row = self.state.rows[self._index(target)]
        return {self.prepared.names[i]: key for i, key in sorted(row.selected.items())}

    @property
    def attempts(self) -> tuple[Attempt, ...]:
        names = self.prepared.names
        return tuple(
            Attempt(
                self.targets[e.unit],
                names[e.node],
                cast(AttemptStatus, e.status.value),
                e.reason,
                e.ref,
                self.prepared._nodes[e.node].iteration,
            )
            for e in self.state.entries
        )

    @overload
    def ledger(self, iterations: Literal[False] = False) -> tuple[tuple[Datum, str, str], ...]: ...

    @overload
    def ledger(self, iterations: Literal[True]) -> tuple[tuple[Datum, str, str, int], ...]: ...

    def ledger(self, iterations: bool = False) -> tuple[tuple[Any, ...], ...]:
        """One terminal per target and operation, dispatched or not; with ``iterations=True`` each entry also
        carries the operation's Repair iteration (0 outside a Repair).

        A node that never ran is ``blocked`` when its target had already failed or closed, else ``cancelled`` if
        the invocation was cancelled; a later cancellation does not relabel an earlier failure's blocked nodes.
        """
        ledger = []
        for d, row in zip(self.targets, self.state.rows):
            failed = bool(row.closed) or KStatus.FAILED in row.status
            stopped = KStatus.CANCELLED if self.state.cancelled and not failed else KStatus.BLOCKED
            ledger += [
                (d, n.name, (stopped if s == KStatus.PENDING else s).value, n.iteration)
                for n, s in zip(self.prepared._nodes, row.status)
            ]
        return tuple(ledger) if iterations else tuple(e[:3] for e in ledger)

    def iterations(self, target: Datum) -> dict[str, int]:
        """Per Repair ``target`` entered, the last iteration it reached (0: only the first evaluation); a Repair on
        an arm the target did not take, or one it never reached, is left out."""
        row = self.state.rows[self._index(target)]
        return {
            r.name: _reached(row, r.bounds) for r in self.prepared._repairs if row.status[r.start] not in _NOT_ENTERED
        }

    def exhausted(self, target: Datum) -> tuple[str, ...]:
        """The Repairs whose every allowed repair ``target`` used (a path fact, never a reason to withhold)."""
        row = self.state.rows[self._index(target)]
        return tuple(
            r.name for r in self.prepared._repairs if r.max_iterations and _reached(row, r.bounds) == r.max_iterations
        )

    def summary(self) -> InspectionSummary:
        p = self.prepared
        dispatched = {e.node for e in self.state.entries}
        silent = all(p._nodes[i].op.requests.bound == "none" for i in dispatched)
        zero_or_unknown = Count(0 if silent else None, "exact" if silent else "unknown")
        retrieved = sum(r.status != "not_started" for r in self.retrievals)
        binding = Count(retrieved)
        requests, seen = self._observed_requests()
        # Context retrievals plus the requests steps reported; only as exact as the reports are complete.
        total = requests if requests.value is None else Count(retrieved + seen, requests.bound)
        plan = p.planned_requests.value
        budget = (
            "unknown"
            if plan is None
            else "exceeded"
            if seen > plan
            else "within"
            if requests.bound == "exact"
            else "unknown"
        )
        return InspectionSummary(
            p.names,
            len(self.targets),
            p.planned_requests,
            tuple(sorted(Counter(o.terminal for o in self.outcomes).items())),
            tuple(sorted(Counter(o.qualification for o in self.outcomes).items())),
            tuple(sorted(Counter(o.reason for o in self.outcomes if o.reason).items())),
            (
                ("binding", binding),
                ("correction", zero_or_unknown),
                ("retry", zero_or_unknown),
                ("total", total),
                ("requests", requests),
            ),
            sum(o.protected for o in self.outcomes),
            self.consistent,
            budget,
            tuple(sorted(Counter(f"{n}={i}" for d in self.targets for n, i in self.iterations(d).items()).items())),
            tuple(sorted(Counter(n for d in self.targets for n in self.exhausted(d)).items())),
        )

    def _observed_requests(self) -> tuple[Count, int]:
        """The reported sum: exact when every dispatched step declared ``none`` or reported (an invocation step
        once), a lower bound when only some reported, unknown when none did; and the sum itself."""
        nodes = self.prepared._nodes
        total, covered, reported = 0, True, False
        for node in {e.node for e in self.state.entries}:
            entries = [e for e in self.state.entries if e.node == node]
            reports = [e.observed_requests for e in entries if e.observed_requests is not None]
            total += sum(reports)
            reported = reported or bool(reports)
            op = nodes[node].op
            needed = 1 if op.scope == "phase_scoped" else len(entries)
            covered = covered and (op.requests.bound == "none" or len(reports) >= needed)
        if covered:
            return Count(total), total
        return (Count(total, "lower") if reported else Count(None, "unknown")), total

    def _final(self, target: Datum) -> Any:
        """The final candidate: the own output of the last text operation on the target's path, or the source text
        when no text operation is on that path; earlier text is never substituted. Callers read it only for an
        available target (see ``_reconcile``)."""
        i = self._index(target)
        row = self.state.rows[i]
        final = _final_candidate(self.prepared, row)
        if isinstance(final, SourceText):
            # The graph's own datum: an equal copy (same identity) may carry other text that nothing checked.
            return self.targets[i].text
        return None if final is None else row.outputs.get(final.node, {}).get("text")

    @cached_property
    def _positions(self) -> dict[Datum, int]:
        return {d: i for i, d in enumerate(self.targets)}

    def _index(self, target: Datum) -> int:
        if target not in self._positions:
            raise GraphRejection("unknown_reference", "target")
        return self._positions[target]


# ---------------------------------------------------------------- execution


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
    return protect_with_outcome_errors(prepared, cancel=cancel, session=session)


def protect_with_outcome_errors(
    prepared: PreparedProtection,
    *,
    cancel: CancelToken | None = None,
    session: Session | None = None,
    on_error: OutcomeErrorHandler | None = None,
) -> ProtectionResult:
    """Private facade entry point for handling linked errors without placing them in the result."""
    if not isinstance(prepared, PreparedProtection) or prepared.seal != _seal(prepared):
        raise GraphRejection("not_prepared")
    _admit(prepared.graph, _operations(prepared._nodes), prepared.limits, prepared.capabilities)
    if _session_mode(session) != prepared.session_mode:
        raise GraphRejection("session_mismatch")
    # Without a Session, a fresh private off/off one: nothing else can hold it, and it accepts nothing.
    session = Session() if session is None else session
    with session._hold(), _measure("graph_protect", **_counts(prepared)) as m:
        result = run_in_frame(_protect, prepared, session, on_error, token=cancel)
        m["terminal_counts"] = dict(Counter(o.terminal for o in result.outcomes))
    return result


def _session_mode(session: Session | None) -> SessionMode:
    if session is not None and not isinstance(session, Session):
        raise GraphRejection("not_a_session")
    return SessionMode() if session is None else session.mode


def _measure(stage: str, **fields: Any) -> contextlib.AbstractContextManager[dict[str, Any]]:
    """A measurement stage when a measurement session can be active (its module is loaded), else a no-op."""
    if "anonymizer.measurement.session" not in sys.modules:
        return contextlib.nullcontext(fields)
    from anonymizer.measurement.recorders import stage_timer

    return stage_timer(stage, **fields)


def _counts(p: PreparedProtection) -> dict[str, int]:
    """The content-free sizes a boundary measurement carries."""
    return {"operation_count": len(p.names), "target_count": len(p.graph.targets)}


_NOT_ENTERED = frozenset({KStatus.PENDING, KStatus.SKIPPED, KStatus.BLOCKED})


def _reached(row: KRow, bounds: tuple[int, ...]) -> int:
    return max((i + 1 for i, b in enumerate(bounds) if row.status[b] == KStatus.SUCCEEDED), default=0)


def _final_candidate(p: PreparedProtection, row: KRow) -> Candidate | None:
    """``row``'s final candidate: the source text or a node's ``text``; None on an unselected path."""
    source = resolve(row, p.plan.exits["text"])
    return None if source is None else SOURCE_TEXT if source.node is None else NodeText(source.node)


def _derives(
    plan: KPlan, source: KSource | KChoice, memo: dict[Hashable, frozenset[Candidate]], row: KRow | None = None
) -> frozenset[Candidate]:
    """The candidate versions ``source`` derives from. The one evidence rule, in two modes.

    Admission (``row`` None) reads every arm of a branch: an output after it derives from what any arm passes on.
    Per path (``row`` given) reads only the arms ``row`` took, and a source off that path derives from nothing. So
    admission's coverage is a superset of any path's: a verifier about a version that is final only on another
    path is counted at admission and on no path.

    A seed derives from the source text when ``_SEED_TABLE`` says it is about it, else from none. Interim rule:
    every output of a text-producing operation derives from the version it emits, so evidence it returns beside
    its text counts as about that text; any other operation's outputs derive from all its inputs.

    ``memo`` holds per node (and, at admission, per ``KChoice`` by ``id``, as in ``_versions``) what it derives
    from, so each is walked once; one memo serves one mode and one row.
    """
    if row is not None:
        found = resolve(row, source)
        if found is None:
            return frozenset()
    elif isinstance(source, KChoice):
        key = ("choice", id(source))
        if key not in memo:
            memo[key] = frozenset().union(*(_derives(plan, alt, memo) for _, _, alt in source.alternatives))
        return memo[key]
    else:
        found = source
    if found.node is None:
        return frozenset() if found.output in _NO_CANDIDATE_SEEDS else frozenset({SOURCE_TEXT})
    node = found.node
    if node not in memo:
        if "text" in plan.nodes[node].outputs:
            memo[node] = frozenset({NodeText(node)})
        else:
            memo[node] = frozenset().union(*(_derives(plan, s, memo, row) for s in plan.sources[node].values()))
    return memo[node]


def _covers(
    p: PreparedProtection,
    row: KRow,
    verifier: int,
    final: Candidate,
    subject: tuple[str, ...],
    memo: dict[Hashable, frozenset[Candidate]],
) -> bool:
    """Whether every subject input of ``verifier``, resolved on the arms ``row`` took, derives from ``final``.

    Admission's coverage is a union over every path; this is the check for the path the target actually took.
    """
    sources = p.plan.sources[verifier]
    return bool(subject) and all(final in _derives(p.plan, sources[input_name], memo, row) for input_name in subject)


def _protect(p: PreparedProtection, session: Session, on_error: OutcomeErrorHandler | None = None) -> ProtectionResult:
    token = current_token()
    cancelled = (lambda: token.cancelled) if token is not None else (lambda: False)
    g = p.graph
    retrievals, bound = _bind(g, p.limits, cancelled)
    mentions: dict[Datum, list] = {}
    for m in sorted(g.mentions, key=lambda m: m.start):
        mentions.setdefault(m.datum, []).append(m)
    view = session._view()
    identities: dict[Datum, list] = {}
    for i in sorted(g.identities, key=lambda i: (i.start, i.end)):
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
                    ContextItem("datum" if isinstance(item, Datum) else "view", len(items), _static_text(item))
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
                "record": g.record_of(d),
                "assess": Assessor(d),
            }
        )
    state = initial_state(p.plan, seeds)
    for u in closed:
        apply(state, KClosed(u, "binding_failed"))
    run = secrets.token_hex(8)
    host = OutcomeRun(p._outcomes, g.targets, on_error) if p._outcomes is not None else None
    try:
        execute(_assessing(p, run), state, cancelled, _mention_review(p), host)
    finally:
        if host is not None:
            host.clear()
    with _measure("graph_reconcile", **_counts(p)) as m:
        result = _reconcile(p, state, tuple(retrievals), run)
        m["terminal_counts"] = dict(Counter(o.terminal for o in result.outcomes))
    return replace(result, session_changes=_accept_decisions(p, state, result.consistent, session))


def _assessing(p: PreparedProtection, run: str) -> KPlan:
    """The plan with each verifier handed the ``assess`` issued for this run and node, and its verdicts attributed.

    An issued ``Assessor`` carries a receipt ``(run, node, iteration)`` and a reference to its target, never the target's text.
    A verdict it made comes back with no ``target``; the graph datum it references is filled in here, so a verdict
    returned for another target keeps that target and breaks attribution.
    """
    datums = {(d._scope, d._id): d for d in p.graph.targets}

    def attributed(a: Any) -> Any:
        if isinstance(a, Assessment) and a.target is None and a._assessor is not None:
            return replace(a, target=datums.get(a._assessor._target))
        return a

    def issuing(node: KNode, index: int) -> KNode:
        phase = node.scope == "phase_scoped"

        def call(**inputs: Any) -> Any:
            seed = inputs["assess"]
            it = p._nodes[index].iteration
            inputs["assess"] = tuple(a._issued(run, index, it) for a in seed) if phase else seed._issued(run, index, it)
            raw = node.impl(**inputs)
            if phase and isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
                return [attributed(a) for a in raw]
            return attributed(raw)

        return replace(node, impl=call)

    return replace(
        p.plan, nodes=tuple(issuing(n, i) if "assess" in n.inputs else n for i, n in enumerate(p.plan.nodes))
    )


def _fresh(a: Assessment, target: Datum, run: str, node: int, iteration: int = 0) -> bool:
    """Whether ``a`` was made by the ``assess`` issued to verifier ``node`` at ``iteration`` for ``target`` in run
    ``run``; a verdict from another visit of the same logical verifier is not."""
    issued = a._assessor
    receipt = (run, node, iteration)
    return issued is not None and issued._receipt == receipt and issued._target == (target._scope, target._id)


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
    decision_outputs = [[output for output, name in node.outputs.items() if name == DECISIONS] for node in p.plan.nodes]
    found: list[tuple[Decision, str]] = []
    for u in _acceptance_order(p.graph):
        row = state.rows[u]
        if any(r.bounds and row.status[r.bounds[0]] not in _NOT_ENTERED for r in p._repairs):
            continue
        outputs = row.outputs
        for i in sorted(outputs):
            found += [(d, p.names[i]) for output in decision_outputs[i] for d in outputs[i][output]]
    return session._accept(found)


def _mention_review(p: PreparedProtection) -> KReview:
    """Check produced mentions at acceptance: each publication's are valid for their target, and the publication
    as a whole fits what remains of ``max_mentions`` after the declared and earlier accepted mentions."""
    room = p.limits.max_mentions - len(p.graph.mentions)
    mention_outputs = [[output for output, name in node.outputs.items() if name == MENTIONS] for node in p.plan.nodes]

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
        status, items, found = "ok", [], kind(src.kind)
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


_Verdict = tuple[Terminal, Qualification, list[Reason]]


def _reconcile(
    p: PreparedProtection,
    state: KState,
    retrievals: tuple[Retrieval, ...],
    run: str,
) -> ProtectionResult:
    """Derive outcomes from the final state: ``qualify`` each target, then ``release`` to a fixed point."""
    failures: dict[int, KEntry] = {}
    for e in state.entries:
        if e.status == KStatus.FAILED:
            failures.setdefault(e.unit, e)
    verdicts, advice, consistent = qualify(p, state, run, failures)
    outcomes = release(p, state, verdicts, advice, failures)
    return ProtectionResult(p, state, retrievals, outcomes, consistent)


def qualify(
    p: PreparedProtection, state: KState, run: str, failures: Mapping[int, KEntry]
) -> tuple[list[_Verdict], list[tuple[Advisory, ...]], bool]:
    """Per target: terminal, qualification and reasons from the verdicts on its path, plus advisories.

    A covering verdict attributed to its target but not made by the ``assess`` its call received (see
    ``_assessing``) is stale: it counts as ``stale_assessment`` for a required check and as ``could_not_assess`` for
    an advisory one. An inconsistent invocation qualifies nothing; its reason comes last.
    """
    g = p.graph
    requires = p.workflow.requires
    checks_of = [[c for c in n.op.checks if c in requires] for n in p._nodes]
    advisory_of = [[c for c in n.op.checks if c not in requires] for n in p._nodes]
    subject_of = [n.op.subject for n in p._nodes]
    advice: list[tuple[Advisory, ...]] = []
    consistent = True
    verdicts: list[_Verdict] = []
    for u, d in enumerate(g.targets):
        row = state.rows[u]
        status = unit_terminal(row, state.cancelled)
        terminal: Terminal = "success" if status == KStatus.SUCCEEDED else cast(Terminal, status.value)
        reasons: list[Reason] = []
        if terminal != "success":
            failed = failures.get(u)
            reasons.append(Reason(row.closed or (failed.reason if failed else terminal)))
        # Unattributed, foreign or swapped evidence from any verifier destroys attribution.
        assessments = [v for out in row.outputs.values() for v in out.values() if isinstance(v, Assessment)]
        consistent = consistent and all(a.target == d for a in assessments)
        final = _final_candidate(p, row)
        memo: dict[Hashable, frozenset[Candidate]] = {}
        verifiers = [
            i
            for i in sorted(p.covering_verifiers)
            if final is not None and _covers(p, row, i, final, subject_of[i], memo)
        ]
        found: list[Advisory] = []
        for i in verifiers:
            a = row.outputs.get(i, {}).get("assessment")
            if a is None or not advisory_of[i]:
                continue
            status = "passed" if a.satisfied is True else "could_not_assess" if a.satisfied is None else "failed"
            cause = "" if status == "passed" else a.reason
            if a.target == d and not _fresh(a, d, run, i, p._nodes[i].iteration):
                status, cause = "could_not_assess", "stale_assessment"
            found += [Advisory(c, p.names[i], status, cause) for c in advisory_of[i]]
        advice.append(tuple(found))
        qual: Qualification
        if terminal != "success":
            qual = "not_met"
        elif not requires:
            qual = "not_assessed"
        else:
            covered: set[str] = set()
            for i in verifiers:
                a: Assessment | None = row.outputs.get(i, {}).get("assessment")
                if a is None:
                    continue
                name, checks = p.names[i], checks_of[i]
                covered.update(checks)
                if a.target == d and not _fresh(a, d, run, i, p._nodes[i].iteration):
                    reasons += [Reason("stale_assessment", c, name) for c in checks]
                elif a.satisfied is None:
                    reasons += [Reason("could_not_assess", c, name, a.reason) for c in checks]
                elif a.satisfied is not True:
                    reasons += [Reason("failed", c, name, a.reason) for c in checks]
            reasons += [Reason("missing", c) for c in requires if c not in covered]
            qual = "not_met" if reasons else "met"
        verdicts.append((terminal, qual, reasons))
    if not consistent:  # the invocation is the whole call: nothing qualifies
        verdicts = [(t, "not_met", [*rs, Reason("inconsistent_invocation")]) for t, _, rs in verdicts]
    return verdicts, advice, consistent


def release(
    p: PreparedProtection,
    state: KState,
    verdicts: list[_Verdict],
    advice: list[tuple[Advisory, ...]],
    failures: Mapping[int, KEntry],
) -> tuple[TargetOutcome, ...]:
    """Release met targets, then withhold to a fixed point by dependency and release unit, naming ``withheld_by``.

    A met target that ends unreleased gets ``withheld`` (or ``annotation``) as its only reason, appended in place to
    that target's reason list in ``verdicts``.
    """
    g = p.graph
    released = {d for d, (_, q, _) in zip(g.targets, verdicts) if q == "met"}
    if p.workflow.release != "protected":
        released = set()
    # Worklist withholding: each target and each group is withheld at most once.
    dependents: dict[Datum, list[Datum]] = {}
    for dep in g.dependencies:
        dependents.setdefault(dep.on, []).append(dep.dependent)
    units = g.release_units(p.partial_release)
    group_of = {m: i for i, members in enumerate(units) for m in members}
    withheld = [d for d in g.targets if d not in released]
    releasable = set(released)
    withheld_by: dict[Datum, list[Datum]] = {}
    spent: set[int] = set()
    for d in withheld:  # grows while iterating
        i = group_of.get(d, -1)
        members = () if i < 0 or i in spent else units[i]
        spent.add(i)
        for nxt in dependents.get(d, ()):
            if nxt in releasable:
                withheld_by.setdefault(nxt, []).append(d)
        for nxt in (*dependents.get(d, ()), *members):
            if nxt in released:
                released.discard(nxt)
                withheld.append(nxt)
    # A group member withheld only by its group names every member withheld for another cause. Those members
    # share one tuple; each has no entry yet, since a member with an entry is itself a cause.
    shared: dict[Datum, tuple[Datum, ...]] = {}
    for i in spent - {-1}:
        members = units[i]
        causes = tuple(m for m in members if m not in releasable or m in withheld_by)
        cause_set = set(causes)
        shared.update((m, causes) for m in members if m not in cause_set)
    outcomes = []
    for u, (d, (terminal, qual, reasons)) in enumerate(zip(g.targets, verdicts)):
        final = _final_candidate(p, state.rows[u])
        # A source-text final is available only once released: compose and the other reads do not check
        # protection, so a target that failed its checks must not hand back its source text.
        available = (
            d in released
            if isinstance(final, SourceText)
            else final is not None and "text" in state.rows[u].outputs.get(final.node, {})
        )
        if qual == "met" and d not in released and not reasons:
            reasons.append(Reason("withheld" if p.workflow.release == "protected" else "annotation"))
        failed = failures.get(u)
        error = failed.error if failed is not None and terminal != "success" else None
        by = shared.get(d) or tuple(withheld_by.get(d, ()))
        outcomes.append(TargetOutcome(terminal, qual, available, d in released, tuple(reasons), error, by, advice[u]))
    return tuple(outcomes)
