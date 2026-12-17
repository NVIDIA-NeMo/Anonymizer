# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Domain-free graph kernel: plan topology, sequential executor, execution frame.

Every type defined here is internal and carries the ``K`` prefix; the kernel names ``anonymizer.graph`` exposes
(``GraphRejection``, ``CancelToken``, ``register_kind``) live in ``public_kernel``.

The kernel knows no Anonymizer artifact kind; layers above register theirs with :func:`register_kind`. Execution runs
a plan's nodes in order over every unit, changing a :class:`KState` only through :func:`apply`; the caller derives
outcomes from the final state.
"""

from __future__ import annotations

import contextvars
import secrets
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from itertools import islice
from types import MappingProxyType
from typing import Any, Literal, NamedTuple, Protocol, TypeVar

from anonymizer.engine.graph_core.observe import activation
from anonymizer.engine.graph_core.public_kernel import CancelToken, GraphRejection, kind

# ---------------------------------------------------------------- plan topology


@dataclass(frozen=True)
class KNode:
    """One operation node with typed inputs and outputs; ``impl`` is a caller-supplied callable.

    ``arms`` lists the branch arms enclosing the node, as ``(selector node, arm key)`` pairs, outermost first;
    ``choices`` is set only on a branch selector and names the arm keys it may return.
    """

    name: str
    inputs: Mapping[str, str]
    outputs: Mapping[str, str]
    impl: Callable[..., Any] = field(repr=False, compare=False)
    scope: Literal["target", "phase_scoped"] = "target"
    arms: tuple[tuple[int, str], ...] = ()
    choices: frozenset[str] = frozenset()


@dataclass(frozen=True)
class KBranch:
    """A selector node, the arms it chooses between and the outputs the selected arm passes on.

    An arm sees what was bound before the branch; what it produces stays inside it except ``outputs``, which after
    the branch read the selected arm's latest value (an arm that does not produce one passes on the value from
    before the branch).
    """

    select: KNode
    arms: tuple[tuple[str, tuple[KNode | KBranch | KScope, ...]], ...]
    outputs: tuple[str, ...]


@dataclass(frozen=True)
class KScope:
    """Items whose outputs stay inside, except those named in ``outputs``, which leave with their latest value."""

    items: tuple[KNode | KBranch | KScope, ...]
    outputs: tuple[str, ...]


class KSource(NamedTuple):
    """Where an input reads: the seed named ``output`` (``node`` is None) or the output ``output`` of node ``node``."""

    node: int | None
    output: str


class KChoice(NamedTuple):
    """An output after a branch: one source per arm, ``(selector, key, source)``; a unit reads the selected one."""

    alternatives: tuple[tuple[int, str, KSource | KChoice], ...]


@dataclass(frozen=True)
class KPlan:
    """Immutable compiled plan: nodes in declared order, each node's input sources and the nodes it waits for.

    ``after`` holds, per node, the earlier nodes that must settle first on a unit's path (a node in another arm
    of the same branch is never on that path). ``exits`` binds each output as it stands after the last node.
    """

    nodes: tuple[KNode, ...]
    sources: tuple[Mapping[str, KSource | KChoice], ...]
    seeds: Mapping[str, str]
    after: tuple[frozenset[int], ...] = ()
    exits: Mapping[str, KSource | KChoice] = field(default_factory=lambda: MappingProxyType({}))


def compile_sequence(nodes: tuple[KNode | KBranch | KScope, ...], seeds: Mapping[str, str]) -> KPlan:
    """Bind each input to the latest earlier output of the same name on its path, else to a seed; check kinds.

    A :class:`KBranch` compiles to its selector followed by each arm's nodes in declared order; a :class:`KScope` to
    its items, after which only its declared outputs stay bound.
    """
    flat: list[KNode] = []
    sources: list[Mapping[str, KSource | KChoice]] = []

    def known(name: str) -> None:
        kind(name)  # raises unknown_kind

    for name in seeds.values():
        known(name)

    def walk(
        items: tuple[KNode | KBranch | KScope, ...],
        latest: dict[str, tuple[KSource | KChoice, str]],
        arms: tuple[tuple[int, str], ...],
    ) -> dict[str, tuple[KSource | KChoice, str]]:
        for item in items:
            if isinstance(item, KScope):
                end = walk(item.items, dict(latest), arms)
                for output in item.outputs:
                    if output not in end:
                        raise GraphRejection("branch_output_unbound", output)
                    latest[output] = end[output]
                continue
            node = item.select if isinstance(item, KBranch) else item
            for name in (*node.inputs.values(), *node.outputs.values()):
                known(name)
            bound: dict[str, KSource | KChoice] = {}
            for input_name, want in node.inputs.items():
                if input_name not in latest:
                    raise GraphRejection("unbound_input", f"{node.name}.{input_name}")
                source, have = latest[input_name]
                if have != want:
                    raise GraphRejection("input_kind_mismatch", f"{node.name}.{input_name}: {have} != {want}")
                bound[input_name] = source
            index = len(flat)
            if not isinstance(item, KBranch):
                flat.append(KNode(node.name, node.inputs, node.outputs, node.impl, node.scope, arms))
                sources.append(MappingProxyType(bound))
                latest.update({output: (KSource(index, output), kind) for output, kind in node.outputs.items()})
                continue
            keys = [key for key, _ in item.arms]
            if len(node.outputs) != 1 or not keys or len(set(keys)) != len(keys):
                raise GraphRejection("invalid_branch", node.name)
            flat.append(KNode(node.name, node.inputs, node.outputs, node.impl, node.scope, arms, frozenset(keys)))
            sources.append(MappingProxyType(bound))
            ends = [(key, walk(body, dict(latest), (*arms, (index, key)))) for key, body in item.arms]
            for output in item.outputs:
                kinds = {end[output][1] for _, end in ends if output in end}
                if len(kinds) != 1 or any(output not in end for _, end in ends):
                    raise GraphRejection("branch_output_unbound", f"{node.name}.{output}")
                latest[output] = (KChoice(tuple((index, key, end[output][0]) for key, end in ends)), kinds.pop())
        return latest

    exits = walk(tuple(nodes), {seed: (KSource(None, seed), name) for seed, name in seeds.items()}, ())

    def apart(a: KNode, b: KNode) -> bool:  # in different arms of one branch
        return any(s == t and k != j for s, k in a.arms for t, j in b.arms)

    after = tuple(frozenset(j for j in range(i) if not apart(flat[j], flat[i])) for i in range(len(flat)))
    return KPlan(
        tuple(flat),
        tuple(sources),
        MappingProxyType(dict(seeds)),
        after,
        MappingProxyType({name: source for name, (source, _) in exits.items()}),
    )


def resolve(row: KRow, source: KSource | KChoice) -> KSource | None:
    """The source ``source`` reads on ``row``'s path; None when its branch has not selected an arm."""
    while isinstance(source, KChoice):
        found = [alt for s, key, alt in source.alternatives if row.selected.get(s) == key]
        if not found:
            return None
        source = found[0]
    return source


_H = TypeVar("_H", bound=Hashable)


def components(sets: Sequence[Iterable[_H]]) -> list[list[int]]:
    """The indices of ``sets`` in connected components, two sets being connected when they share a member.

    Each component lists its indices in ascending order, and the components are ordered by their lowest index.
    """
    parent = list(range(len(sets)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]  # path halving
            i = parent[i]
        return i

    owner: dict[_H, int] = {}
    for i, members in enumerate(sets):
        for m in members:
            if (j := owner.setdefault(m, i)) != i:
                parent[root(i)] = root(j)
    by_root: dict[int, list[int]] = {}
    for i in range(len(sets)):
        by_root.setdefault(root(i), []).append(i)
    return list(by_root.values())


# ---------------------------------------------------------------- sequential executor


class KStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"  # in a branch arm the unit's selector did not choose


SETTLED = frozenset({KStatus.SUCCEEDED, KStatus.SKIPPED})


@dataclass(frozen=True)
class KEntry:
    """One accounting entry per actual dispatch.

    ``observed_requests`` is what the callable reported, ``None`` when it reported nothing. A phase-scoped
    call is one call over all its units, so its count is recorded once, on the first unit's entry.
    """

    unit: int
    node: int
    status: KStatus
    reason: str = ""
    error: BaseException | None = field(default=None, repr=False, compare=False)
    ref: str = field(default_factory=lambda: secrets.token_hex(8))  # random, invocation-local
    observed_requests: int | None = None


@dataclass
class KRow:
    """One unit's node statuses, seed values, node outputs by node index, pre-dispatch close and the arm each
    branch selector chose for it."""

    status: list[KStatus]
    seeds: Mapping[str, Any]
    outputs: dict[int, Mapping[str, Any]] = field(default_factory=dict)
    closed: str = ""
    selected: dict[int, str] = field(default_factory=dict)


@dataclass
class KState:
    """Rows in unit order and entries in dispatch order, changed in place by :func:`apply`."""

    rows: list[KRow] = field(repr=False)
    history: list[KEntry] = field(default_factory=list, repr=False)
    cancelled: bool = False

    @property
    def entries(self) -> tuple[KEntry, ...]:
        return tuple(self.history)


class KDispatched(NamedTuple):
    unit: int
    node: int


class KCompleted(NamedTuple):
    unit: int
    node: int
    outputs: Mapping[str, Any]
    observed: int | None = None


class KFailed(NamedTuple):
    unit: int
    node: int
    reason: str
    error: BaseException | None = None
    observed: int | None = None


class KClosed(NamedTuple):
    """A unit closed before dispatch (e.g. its binding failed); its nodes become blocked."""

    unit: int
    reason: str


class KCancelRequested(NamedTuple): ...


class KSelected(NamedTuple):
    """A succeeded selector chose ``key`` for ``unit``; the nodes in ``skip`` (the other arms) become skipped."""

    unit: int
    node: int
    key: str
    skip: tuple[int, ...]


KEvent = KDispatched | KCompleted | KFailed | KClosed | KCancelRequested | KSelected


def initial_state(plan: KPlan, seeds: list[Mapping[str, Any]]) -> KState:
    return KState([KRow([KStatus.PENDING] * len(plan.nodes), MappingProxyType(dict(s))) for s in seeds])


def apply(state: KState, event: KEvent) -> None:
    """Apply one event in place. Accepted terminals are immutable: a later event cannot rewrite them."""
    match event:
        case KCancelRequested():
            state.cancelled = True
        case KClosed(unit, reason):
            row = state.rows[unit]
            if not row.closed:
                row.status = [KStatus.BLOCKED if s == KStatus.PENDING else s for s in row.status]
                row.closed = reason
        case KDispatched(unit, node):
            row = state.rows[unit]
            if state.cancelled or row.status[node] != KStatus.PENDING:
                raise RuntimeError(f"dispatch refused: {row.status[node].value!r}, cancelled={state.cancelled}")
            row.status[node] = KStatus.RUNNING
        case KCompleted(unit, node, outputs, observed):
            row = state.rows[unit]
            if row.status[node] == KStatus.RUNNING:
                row.status[node] = KStatus.SUCCEEDED
                row.outputs[node] = outputs
                state.history.append(KEntry(unit, node, KStatus.SUCCEEDED, observed_requests=observed))
        case KSelected(unit, node, key, skip):
            row = state.rows[unit]
            if row.status[node] == KStatus.SUCCEEDED and node not in row.selected:
                row.selected[node] = key
                for i in skip:
                    if row.status[i] == KStatus.PENDING:
                        row.status[i] = KStatus.SKIPPED
        case KFailed(unit, node, reason, error, observed):
            row = state.rows[unit]
            if row.status[node] == KStatus.RUNNING:
                # Dependents stay pending and never run; the ledger reports them blocked.
                row.status[node] = KStatus.FAILED
                state.history.append(KEntry(unit, node, KStatus.FAILED, reason, error, observed_requests=observed))


def unit_terminal(row: KRow, cancelled: bool) -> KStatus:
    """Derived per-unit status: failed, cancelled (stopped before all nodes ran), succeeded or blocked."""
    if row.closed or KStatus.FAILED in row.status:
        return KStatus.FAILED
    if all(s in SETTLED for s in row.status):
        return KStatus.SUCCEEDED
    return KStatus.CANCELLED if cancelled and KStatus.PENDING in row.status else KStatus.BLOCKED


def _after(plan: KPlan, node: int) -> Iterable[int]:
    return plan.after[node] if plan.after else range(node)


def _ready(plan: KPlan, row: KRow, node: int) -> bool:
    """Whether ``node`` may run for ``row``: pending, and every node before it on the row's path settled."""
    return (
        not row.closed
        and row.status[node] == KStatus.PENDING
        and all(row.status[j] in SETTLED for j in _after(plan, node))
    )


def _reachable(plan: KPlan, row: KRow, node: int) -> bool:
    """Whether ``node`` may still become ready for ``row`` (nothing before it on the path failed or was closed)."""
    return (
        not row.closed
        and row.status[node] == KStatus.PENDING
        and all(row.status[j] != KStatus.FAILED for j in _after(plan, node))
    )


def ready(plan: KPlan, state: KState) -> list[tuple[int, int]]:
    """Every ``(unit, node)`` that may be dispatched now, node-major; a phase-scoped node is offered once each unit
    that can still reach it is ready for it, so it is one call over all of them."""
    found: list[tuple[int, int]] = []
    for index, node in enumerate(plan.nodes):
        units = [u for u, row in enumerate(state.rows) if _ready(plan, row, index)]
        if node.scope == "phase_scoped" and any(
            _reachable(plan, row, index) and u not in units for u, row in enumerate(state.rows)
        ):
            continue
        found += [(u, index) for u in units]
    return found


def _inputs(plan: KPlan, row: KRow, node: int) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for input_name, bound in plan.sources[node].items():
        source = resolve(row, bound)
        if source is None:
            raise RuntimeError(f"unresolved input {plan.nodes[node].name}.{input_name}")
        origin = row.seeds if source.node is None else row.outputs[source.node]
        values[input_name] = origin[input_name]
    return values


def _choose(plan: KPlan, state: KState, index: int, unit: int) -> None:
    """After a selector succeeded: record its arm and skip the other arms' nodes for ``unit``."""
    node = plan.nodes[index]
    row = state.rows[unit]
    if not node.choices or row.status[index] != KStatus.SUCCEEDED:
        return
    key = next(iter(row.outputs[index].values()))
    skip = tuple(i for i, n in enumerate(plan.nodes) if any(s == index and k != key for s, k in n.arms))
    apply(state, KSelected(unit, index, key, skip))


def _outputs(node: KNode, raw: Any) -> dict[str, Any]:
    outputs = list(node.outputs)
    if len(outputs) == 1:
        raw = {outputs[0]: raw}
    if not isinstance(raw, Mapping) or set(raw) != set(outputs):
        raise TypeError("output names mismatch")
    accepted: dict[str, Any] = {}
    if node.choices and not all(isinstance(v, str) and v in node.choices for v in raw.values()):
        raise _KNoPath(f"{node.name} selected {list(raw.values())!r}, not one of {sorted(node.choices)}")
    for output, value in raw.items():
        found = kind(node.outputs[output])
        if not found.check(value):
            raise TypeError(f"output {output!r} is not of kind {node.outputs[output]!r}")
        accepted[output] = found.copy(value) if found.copy else value
    return accepted


class _KNoPath(TypeError):
    """A selector returned a key that names none of its arms."""


# Called with a node index and one publication's (unit, outputs); returns a failure reason for each unit it rejects.
# It may replace an accepted unit's output value with an equal one (a mention rebound onto the graph's own datum).
KReview = Callable[[int, list[tuple[int, dict[str, Any]]]], Mapping[int, str]]


class KHost(Protocol):
    """An optional execution-local host for private arguments and invocation publications."""

    def inputs(self, node: int) -> Mapping[str, Any]: ...

    def publication(self, node: int, units: Sequence[int], raw: Sequence[Any]) -> Sequence[Any]: ...

    def error(self, node: int, unit: int, error: Exception) -> Exception | None: ...


def _publish(
    node: KNode,
    index: int,
    published: list[tuple[int, Any, int | None]],
    review: KReview | None,
    host: KHost | None,
) -> dict[int, KEvent]:
    """One event per unit of one publication: every value is checked and ``review`` sees the whole publication
    before any unit completes; a returned value that is not the node's outputs fails as ``invalid_output``."""
    events: dict[int, KEvent] = {}
    accepted: list[tuple[int, dict[str, Any], int | None]] = []
    for unit, raw, observed in published:
        try:
            accepted.append((unit, _outputs(node, raw), observed))
        except _KNoPath as exc:
            error = host.error(index, unit, exc) if host is not None else exc
            events[unit] = KFailed(unit, index, "no_eligible_path", error, observed)
        except Exception as exc:  # a registered kind's check or copy may raise anything
            error = host.error(index, unit, exc) if host is not None else exc
            events[unit] = KFailed(unit, index, "invalid_output", error, observed)
    rejected = review(index, [(unit, outputs) for unit, outputs, _ in accepted]) if review and accepted else {}
    for unit, outputs, observed in accepted:
        reason = rejected.get(unit)
        events[unit] = (
            KFailed(unit, index, reason, None, observed)
            if reason
            else KCompleted(unit, index, MappingProxyType(outputs), observed)
        )
    return events


def _run_target(plan: KPlan, state: KState, index: int, unit: int, review: KReview | None, host: KHost | None) -> None:
    """One call for one unit; a raised ``Exception`` fails the unit as ``raised``."""
    apply(state, KDispatched(unit, index))
    node = plan.nodes[index]
    with activation() as observed:
        try:
            inputs = _inputs(plan, state.rows[unit], index)
            if host is not None:
                inputs.update(host.inputs(index))
            raw = node.impl(**inputs)
        except Exception as exc:
            error = host.error(index, unit, exc) if host is not None else exc
            apply(state, KFailed(unit, index, "raised", error, observed.requests))
            return
    apply(state, _publish(node, index, [(unit, raw, observed.requests)], review, host)[unit])


def _invocation_entries(raw: Any, expected: int) -> Sequence[Any]:
    """Validate the phase reply, including errors raised while materializing a custom sequence."""
    size = len(raw) if hasattr(raw, "__len__") else None
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and size == expected:
        if type(raw) in (list, tuple):
            return raw
        entries = tuple(islice(raw, expected + 1))
        if len(entries) == expected:
            return entries
        size = len(entries)
    detail = f" of length {size}" if size is not None else ""
    raise TypeError(f"invocation operation returned {type(raw).__name__}{detail}, expected {expected} entries")


def _run_invocation(
    plan: KPlan, state: KState, index: int, units: list[int], review: KReview | None, host: KHost | None
) -> None:
    """One call over every unit; a returned ``None`` is ``missing_output``, an ``Exception`` instance ``raised``."""
    for unit in units:
        apply(state, KDispatched(unit, index))
    node = plan.nodes[index]
    calls = [_inputs(plan, state.rows[unit], index) for unit in units]
    raised: Exception | None = None
    raw: Any = None
    with activation() as observed:
        try:
            inputs = {input_name: tuple(args[input_name] for args in calls) for input_name in node.inputs}
            if host is not None:
                inputs.update(host.inputs(index))
            raw = node.impl(**inputs)
        except Exception as exc:
            raised = exc
    first = {units[0]: observed.requests}
    if raised is not None:
        for unit in units:
            error = host.error(index, unit, raised) if host is not None else raised
            apply(state, KFailed(unit, index, "raised", error, first.get(unit)))
        return
    try:
        entries = _invocation_entries(raw, len(units))
        if host is not None:
            entries = host.publication(index, units, entries)
    except Exception as exc:
        for unit in units:
            error = host.error(index, unit, exc) if host is not None else exc
            apply(state, KFailed(unit, index, "invalid_output", error, first.get(unit)))
        return
    events: dict[int, KEvent] = {}
    published: list[tuple[int, Any, int | None]] = []
    for unit, entry in zip(units, entries):
        count = first.get(unit)
        match entry:
            case None:
                events[unit] = KFailed(unit, index, "missing_output", None, count)
            case Exception():
                error = host.error(index, unit, entry) if host is not None else entry
                events[unit] = KFailed(unit, index, "raised", error, count)
            case _:
                published.append((unit, entry, count))
    events.update(_publish(node, index, published, review, host))
    for unit in units:
        apply(state, events[unit])


def execute(
    plan: KPlan,
    state: KState,
    cancelled: Callable[[], bool],
    review: KReview | None = None,
    host: KHost | None = None,
) -> None:
    """Run the nodes in order, each over every unit ready for it in order, on the calling thread.

    A unit is ready for a node once every node before it on that unit's own path has settled; a branch selector
    chooses the unit's path and the other arms' nodes are skipped. ``review`` checks each publication (one call's
    accepted outputs) before any of its units completes.

    Cancellation is checked before each per-target call and the invocation call. An ``Exception`` fails its unit
    (an invocation: every unit); ``BaseException`` (``KeyboardInterrupt``) propagates unchanged.
    """
    for index in range(len(plan.nodes)):
        units = [unit for unit, row in enumerate(state.rows) if _ready(plan, row, index)]
        if not step(plan, state, [(u, index) for u in units], cancelled, review, host):
            return
    if cancelled():
        apply(state, KCancelRequested())


def step(
    plan: KPlan,
    state: KState,
    work: Sequence[tuple[int, int]],
    cancelled: Callable[[], bool],
    review: KReview | None = None,
    host: KHost | None = None,
) -> bool:
    """Dispatch ``work``, pairs offered by :func:`ready` for one node, in order; False once cancelled.

    A phase-scoped node's pairs are one call. :func:`execute` is the default schedule; any order that only
    dispatches what :func:`ready` offers is a legal one.
    """
    if not work:
        return True
    index = work[0][1]
    if any(i != index for _, i in work):
        raise ValueError("step dispatches one node")
    units = [u for u, _ in work]
    if plan.nodes[index].scope == "phase_scoped":
        if cancelled():
            apply(state, KCancelRequested())
            return False
        _run_invocation(plan, state, index, units, review, host)
        for unit in units:
            _choose(plan, state, index, unit)
    else:
        for unit in units:
            if cancelled():
                apply(state, KCancelRequested())
                return False
            _run_target(plan, state, index, unit, review, host)
            _choose(plan, state, index, unit)  # before the next check, so a completed choice survives cancellation
    return True


# ---------------------------------------------------------------- execution frame and cancellation


_FRAME_TOKEN: contextvars.ContextVar[CancelToken | None] = contextvars.ContextVar(
    "anonymizer_graph_frame", default=None
)


def current_token() -> CancelToken | None:
    """The cancellation token of the innermost running frame, if any."""
    return _FRAME_TOKEN.get()


def run_in_frame(fn: Callable[..., Any], *args: Any, token: CancelToken | None = None, **kwargs: Any) -> Any:
    """Run ``fn`` on the calling thread in a copy of the calling context (copy-in without copy-out)."""
    # A fresh token per frame: the caller's token is followed, never re-parented.
    frame_token = CancelToken()
    frame_token._follows = tuple(t for t in (token, _FRAME_TOKEN.get()) if t is not None)
    frame = contextvars.copy_context()
    frame.run(_FRAME_TOKEN.set, frame_token)
    return frame.run(fn, *args, **kwargs)
