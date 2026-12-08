# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Domain-free graph kernel: artifact-kind registry, plan topology, sequential executor, execution frame.

The kernel knows no Anonymizer artifact kind; layers above register theirs with :func:`register_kind`. Execution runs
a plan's nodes in order over every unit, changing a :class:`State` only through :func:`apply`; the caller derives
outcomes from the final state.
"""

from __future__ import annotations

import contextvars
import secrets
import threading
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Literal, NamedTuple, Self, TypeVar

from anonymizer.engine.graph_core.observe import activation


class GraphRejection(ValueError):
    """Typed rejection raised before any callback runs. Not an ``AnonymizerError``.

    Every rejection is a ``ValueError``. A rejection whose code is in ``_TYPE_ERROR_CODES`` is also a ``TypeError``.
    A code is listed there only if every site that raises it rejects a caller value for its Python type.
    """

    def __new__(cls, code: str, *args: Any, **kwargs: Any) -> Self:
        return super().__new__(_TypeRejection if cls is GraphRejection and code in _TYPE_ERROR_CODES else cls)  # ty: ignore[invalid-return-type]

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


class _TypeRejection(GraphRejection, TypeError):
    """The class ``GraphRejection(code)`` takes for a code in ``_TYPE_ERROR_CODES``."""


_TYPE_ERROR_CODES = frozenset({"datum_not_text", "names_not_tuple"})


# ---------------------------------------------------------------- artifact kinds (routes register their own)


@dataclass(frozen=True)
class ArtifactKind:
    """A registered value kind for typed operation inputs and outputs: a membership check, an optional UTF-8 byte
    measure and an optional copy applied to each accepted value, so the producer cannot change it afterwards."""

    name: str
    check: Callable[[Any], bool]
    measure: Callable[[Any], int | None] | None = None
    copy: Callable[[Any], Any] | None = None


_KINDS: dict[str, ArtifactKind] = {}
_KINDS_LOCK = threading.Lock()


def register_kind(
    name: str,
    check: Callable[[Any], bool],
    measure: Callable[[Any], int | None] | None = None,
    copy: Callable[[Any], Any] | None = None,
) -> str:
    """Register an artifact kind once; re-registering the same name returns it unchanged (idempotent by name)."""
    with _KINDS_LOCK:
        _KINDS.setdefault(name, ArtifactKind(name, check, measure, copy))
    return name


def kind(name: str) -> ArtifactKind:
    found = _KINDS.get(name)
    if found is None:
        raise GraphRejection("unknown_kind", repr(name))
    return found


# ---------------------------------------------------------------- plan topology


@dataclass(frozen=True)
class Node:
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
class Branch:
    """A selector node, the arms it chooses between and the outputs the selected arm passes on.

    An arm sees what was bound before the branch; what it produces stays inside it except ``outputs``, which after
    the branch read the selected arm's latest value (an arm that does not produce one passes on the value from
    before the branch).
    """

    select: Node
    arms: tuple[tuple[str, tuple[Node | Branch | Scope, ...]], ...]
    outputs: tuple[str, ...]


@dataclass(frozen=True)
class Scope:
    """Items whose outputs stay inside, except those named in ``outputs``, which leave with their latest value."""

    items: tuple[Node | Branch | Scope, ...]
    outputs: tuple[str, ...]


class Source(NamedTuple):
    """Where an input reads: the seed named ``output`` (``node`` is None) or the output ``output`` of node ``node``."""

    node: int | None
    output: str


class Choice(NamedTuple):
    """An output after a branch: one source per arm, ``(selector, key, source)``; a unit reads the selected one."""

    alternatives: tuple[tuple[int, str, Source | Choice], ...]


@dataclass(frozen=True)
class Plan:
    """Immutable compiled plan: nodes in declared order, each node's input sources and the nodes it waits for.

    ``after`` holds, per node, the earlier nodes that must settle first on a unit's path (a node in another arm
    of the same branch is never on that path). ``exits`` binds each output as it stands after the last node.
    """

    nodes: tuple[Node, ...]
    sources: tuple[Mapping[str, Source | Choice], ...]
    seeds: Mapping[str, str]
    after: tuple[frozenset[int], ...] = ()
    exits: Mapping[str, Source | Choice] = field(default_factory=lambda: MappingProxyType({}))


def compile_sequence(nodes: tuple[Node | Branch | Scope, ...], seeds: Mapping[str, str]) -> Plan:
    """Bind each input to the latest earlier output of the same name on its path, else to a seed; check kinds.

    A :class:`Branch` compiles to its selector followed by each arm's nodes in declared order; a :class:`Scope` to
    its items, after which only its declared outputs stay bound.
    """
    flat: list[Node] = []
    sources: list[Mapping[str, Source | Choice]] = []

    def known(name: str) -> None:
        if name not in _KINDS:
            raise GraphRejection("unknown_kind", repr(name))

    for name in seeds.values():
        known(name)

    def walk(
        items: tuple[Node | Branch | Scope, ...],
        latest: dict[str, tuple[Source | Choice, str]],
        arms: tuple[tuple[int, str], ...],
    ) -> dict[str, tuple[Source | Choice, str]]:
        for item in items:
            if isinstance(item, Scope):
                end = walk(item.items, dict(latest), arms)
                for output in item.outputs:
                    if output not in end:
                        raise GraphRejection("branch_output_unbound", output)
                    latest[output] = end[output]
                continue
            node = item.select if isinstance(item, Branch) else item
            for name in (*node.inputs.values(), *node.outputs.values()):
                known(name)
            bound: dict[str, Source | Choice] = {}
            for input_name, want in node.inputs.items():
                if input_name not in latest:
                    raise GraphRejection("unbound_input", f"{node.name}.{input_name}")
                source, have = latest[input_name]
                if have != want:
                    raise GraphRejection("input_kind_mismatch", f"{node.name}.{input_name}: {have} != {want}")
                bound[input_name] = source
            index = len(flat)
            if not isinstance(item, Branch):
                flat.append(Node(node.name, node.inputs, node.outputs, node.impl, node.scope, arms))
                sources.append(MappingProxyType(bound))
                latest.update({output: (Source(index, output), kind) for output, kind in node.outputs.items()})
                continue
            keys = [key for key, _ in item.arms]
            if len(node.outputs) != 1 or not keys or len(set(keys)) != len(keys):
                raise GraphRejection("invalid_branch", node.name)
            flat.append(Node(node.name, node.inputs, node.outputs, node.impl, node.scope, arms, frozenset(keys)))
            sources.append(MappingProxyType(bound))
            ends = [(key, walk(body, dict(latest), (*arms, (index, key)))) for key, body in item.arms]
            for output in item.outputs:
                kinds = {end[output][1] for _, end in ends if output in end}
                if len(kinds) != 1 or any(output not in end for _, end in ends):
                    raise GraphRejection("branch_output_unbound", f"{node.name}.{output}")
                latest[output] = (Choice(tuple((index, key, end[output][0]) for key, end in ends)), kinds.pop())
        return latest

    exits = walk(tuple(nodes), {seed: (Source(None, seed), name) for seed, name in seeds.items()}, ())

    def apart(a: Node, b: Node) -> bool:  # in different arms of one branch
        return any(s == t and k != j for s, k in a.arms for t, j in b.arms)

    after = tuple(frozenset(j for j in range(i) if not apart(flat[j], flat[i])) for i in range(len(flat)))
    return Plan(
        tuple(flat),
        tuple(sources),
        MappingProxyType(dict(seeds)),
        after,
        MappingProxyType({name: source for name, (source, _) in exits.items()}),
    )


def resolve(row: Row, source: Source | Choice) -> Source | None:
    """The source ``source`` reads on ``row``'s path; None when its branch has not selected an arm."""
    while isinstance(source, Choice):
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


class Status(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"  # in a branch arm the unit's selector did not choose


SETTLED = frozenset({Status.SUCCEEDED, Status.SKIPPED})


@dataclass(frozen=True)
class Entry:
    """One accounting entry per actual dispatch.

    ``observed_requests`` is what the callable reported, ``None`` when it reported nothing. A phase-scoped
    call is one call over all its units, so its count is recorded once, on the first unit's entry.
    """

    unit: int
    node: int
    status: Status
    reason: str = ""
    error: BaseException | None = field(default=None, repr=False, compare=False)
    ref: str = field(default_factory=lambda: secrets.token_hex(8))  # random, invocation-local
    observed_requests: int | None = None


@dataclass
class Row:
    """One unit's node statuses, seed values, node outputs by node index, pre-dispatch close and the arm each
    branch selector chose for it."""

    status: list[Status]
    seeds: Mapping[str, Any]
    outputs: dict[int, Mapping[str, Any]] = field(default_factory=dict)
    closed: str = ""
    selected: dict[int, str] = field(default_factory=dict)


@dataclass
class State:
    """Rows in unit order and entries in dispatch order, changed in place by :func:`apply`."""

    rows: list[Row] = field(repr=False)
    history: list[Entry] = field(default_factory=list, repr=False)
    cancelled: bool = False

    @property
    def entries(self) -> tuple[Entry, ...]:
        return tuple(self.history)


class Dispatched(NamedTuple):
    unit: int
    node: int


class Completed(NamedTuple):
    unit: int
    node: int
    outputs: Mapping[str, Any]
    observed: int | None = None


class Failed(NamedTuple):
    unit: int
    node: int
    reason: str
    error: BaseException | None = None
    observed: int | None = None


class Closed(NamedTuple):
    """A unit closed before dispatch (e.g. its binding failed); its nodes become blocked."""

    unit: int
    reason: str


class CancelRequested(NamedTuple): ...


class Selected(NamedTuple):
    """A succeeded selector chose ``key`` for ``unit``; the nodes in ``skip`` (the other arms) become skipped."""

    unit: int
    node: int
    key: str
    skip: tuple[int, ...]


Event = Dispatched | Completed | Failed | Closed | CancelRequested | Selected


def initial_state(plan: Plan, seeds: list[Mapping[str, Any]]) -> State:
    return State([Row([Status.PENDING] * len(plan.nodes), MappingProxyType(dict(s))) for s in seeds])


def apply(state: State, event: Event) -> None:
    """Apply one event in place. Accepted terminals are immutable: a later event cannot rewrite them."""
    match event:
        case CancelRequested():
            state.cancelled = True
        case Closed(unit, reason):
            row = state.rows[unit]
            if not row.closed:
                row.status = [Status.BLOCKED if s == Status.PENDING else s for s in row.status]
                row.closed = reason
        case Dispatched(unit, node):
            row = state.rows[unit]
            if state.cancelled or row.status[node] != Status.PENDING:
                raise RuntimeError(f"dispatch refused: {row.status[node].value!r}, cancelled={state.cancelled}")
            row.status[node] = Status.RUNNING
        case Completed(unit, node, outputs, observed):
            row = state.rows[unit]
            if row.status[node] == Status.RUNNING:
                row.status[node] = Status.SUCCEEDED
                row.outputs[node] = outputs
                state.history.append(Entry(unit, node, Status.SUCCEEDED, observed_requests=observed))
        case Selected(unit, node, key, skip):
            row = state.rows[unit]
            if row.status[node] == Status.SUCCEEDED and node not in row.selected:
                row.selected[node] = key
                for i in skip:
                    if row.status[i] == Status.PENDING:
                        row.status[i] = Status.SKIPPED
        case Failed(unit, node, reason, error, observed):
            row = state.rows[unit]
            if row.status[node] == Status.RUNNING:
                # Dependents stay pending and never run; the ledger reports them blocked.
                row.status[node] = Status.FAILED
                state.history.append(Entry(unit, node, Status.FAILED, reason, error, observed_requests=observed))


def unit_terminal(row: Row, cancelled: bool) -> Status:
    """Derived per-unit status: failed, cancelled (stopped before all nodes ran), succeeded or blocked."""
    if row.closed or Status.FAILED in row.status:
        return Status.FAILED
    if all(s in SETTLED for s in row.status):
        return Status.SUCCEEDED
    return Status.CANCELLED if cancelled and Status.PENDING in row.status else Status.BLOCKED


def _after(plan: Plan, node: int) -> Iterable[int]:
    return plan.after[node] if plan.after else range(node)


def _ready(plan: Plan, row: Row, node: int) -> bool:
    """Whether ``node`` may run for ``row``: pending, and every node before it on the row's path settled."""
    return (
        not row.closed
        and row.status[node] == Status.PENDING
        and all(row.status[j] in SETTLED for j in _after(plan, node))
    )


def _reachable(plan: Plan, row: Row, node: int) -> bool:
    """Whether ``node`` may still become ready for ``row`` (nothing before it on the path failed or was closed)."""
    return (
        not row.closed
        and row.status[node] == Status.PENDING
        and all(row.status[j] != Status.FAILED for j in _after(plan, node))
    )


def ready(plan: Plan, state: State) -> list[tuple[int, int]]:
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


def _inputs(plan: Plan, row: Row, node: int) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for input_name, bound in plan.sources[node].items():
        source = resolve(row, bound)
        if source is None:
            raise RuntimeError(f"unresolved input {plan.nodes[node].name}.{input_name}")
        origin = row.seeds if source.node is None else row.outputs[source.node]
        values[input_name] = origin[input_name]
    return values


def _choose(plan: Plan, state: State, index: int, unit: int) -> None:
    """After a selector succeeded: record its arm and skip the other arms' nodes for ``unit``."""
    node = plan.nodes[index]
    row = state.rows[unit]
    if not node.choices or row.status[index] != Status.SUCCEEDED:
        return
    key = next(iter(row.outputs[index].values()))
    skip = tuple(i for i, n in enumerate(plan.nodes) if any(s == index and k != key for s, k in n.arms))
    apply(state, Selected(unit, index, key, skip))


def _outputs(node: Node, raw: Any) -> dict[str, Any]:
    outputs = list(node.outputs)
    if len(outputs) == 1:
        raw = {outputs[0]: raw}
    if not isinstance(raw, Mapping) or set(raw) != set(outputs):
        raise TypeError("output names mismatch")
    accepted: dict[str, Any] = {}
    if node.choices and not all(isinstance(v, str) and v in node.choices for v in raw.values()):
        raise _NoPath(f"{node.name} selected {list(raw.values())!r}, not one of {sorted(node.choices)}")
    for output, value in raw.items():
        found = kind(node.outputs[output])
        if not found.check(value):
            raise TypeError(f"output {output!r} is not of kind {node.outputs[output]!r}")
        accepted[output] = found.copy(value) if found.copy else value
    return accepted


class _NoPath(TypeError):
    """A selector returned a key that names none of its arms."""


# Called with a node index and one publication's (unit, outputs); returns a failure reason for each unit it rejects.
# It may replace an accepted unit's output value with an equal one (a mention rebound onto the graph's own datum).
Review = Callable[[int, list[tuple[int, dict[str, Any]]]], Mapping[int, str]]


def _publish(
    node: Node, index: int, published: list[tuple[int, Any, int | None]], review: Review | None
) -> dict[int, Event]:
    """One event per unit of one publication: every value is checked and ``review`` sees the whole publication
    before any unit completes; a returned value that is not the node's outputs fails as ``invalid_output``."""
    events: dict[int, Event] = {}
    accepted: list[tuple[int, dict[str, Any], int | None]] = []
    for unit, raw, observed in published:
        try:
            accepted.append((unit, _outputs(node, raw), observed))
        except _NoPath as exc:
            events[unit] = Failed(unit, index, "no_eligible_path", exc, observed)
        except Exception as exc:  # a registered kind's check or copy may raise anything
            events[unit] = Failed(unit, index, "invalid_output", exc, observed)
    rejected = review(index, [(unit, outputs) for unit, outputs, _ in accepted]) if review and accepted else {}
    for unit, outputs, observed in accepted:
        reason = rejected.get(unit)
        events[unit] = (
            Failed(unit, index, reason, None, observed)
            if reason
            else Completed(unit, index, MappingProxyType(outputs), observed)
        )
    return events


def _run_target(plan: Plan, state: State, index: int, unit: int, review: Review | None) -> None:
    """One call for one unit; a raised ``Exception`` fails the unit as ``raised``."""
    apply(state, Dispatched(unit, index))
    node = plan.nodes[index]
    with activation() as observed:
        try:
            raw = node.impl(**_inputs(plan, state.rows[unit], index))
        except Exception as exc:
            apply(state, Failed(unit, index, "raised", exc, observed.requests))
            return
    apply(state, _publish(node, index, [(unit, raw, observed.requests)], review)[unit])


def _run_invocation(plan: Plan, state: State, index: int, units: list[int], review: Review | None) -> None:
    """One call over every unit; a returned ``None`` is ``missing_output``, an ``Exception`` instance ``raised``."""
    for unit in units:
        apply(state, Dispatched(unit, index))
    node = plan.nodes[index]
    calls = [_inputs(plan, state.rows[unit], index) for unit in units]
    raised: Exception | None = None
    raw: Any = None
    with activation() as observed:
        try:
            raw = node.impl(**{input_name: tuple(args[input_name] for args in calls) for input_name in node.inputs})
        except Exception as exc:
            raised = exc
    first = {units[0]: observed.requests}
    if raised is not None:
        for unit in units:
            apply(state, Failed(unit, index, "raised", raised, first.get(unit)))
        return
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) != len(units):
        size = f" of length {len(raw)}" if hasattr(raw, "__len__") else ""
        error = TypeError(f"invocation operation returned {type(raw).__name__}{size}, expected {len(units)} entries")
        for unit in units:
            apply(state, Failed(unit, index, "invalid_output", error, first.get(unit)))
        return
    events: dict[int, Event] = {}
    published: list[tuple[int, Any, int | None]] = []
    for unit, entry in zip(units, raw):
        count = first.get(unit)
        match entry:
            case None:
                events[unit] = Failed(unit, index, "missing_output", None, count)
            case Exception():
                events[unit] = Failed(unit, index, "raised", entry, count)
            case _:
                published.append((unit, entry, count))
    events.update(_publish(node, index, published, review))
    for unit in units:
        apply(state, events[unit])


def execute(plan: Plan, state: State, cancelled: Callable[[], bool], review: Review | None = None) -> None:
    """Run the nodes in order, each over every unit ready for it in order, on the calling thread.

    A unit is ready for a node once every node before it on that unit's own path has settled; a branch selector
    chooses the unit's path and the other arms' nodes are skipped. ``review`` checks each publication (one call's
    accepted outputs) before any of its units completes.

    Cancellation is checked before each per-target call and the invocation call. An ``Exception`` fails its unit
    (an invocation: every unit); ``BaseException`` (``KeyboardInterrupt``) propagates unchanged.
    """
    for index, node in enumerate(plan.nodes):
        units = [unit for unit, row in enumerate(state.rows) if _ready(plan, row, index)]
        if not step(plan, state, [(u, index) for u in units], cancelled, review):
            return
    if cancelled():
        apply(state, CancelRequested())


def step(
    plan: Plan,
    state: State,
    work: Sequence[tuple[int, int]],
    cancelled: Callable[[], bool],
    review: Review | None = None,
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
            apply(state, CancelRequested())
            return False
        _run_invocation(plan, state, index, units, review)
        for unit in units:
            _choose(plan, state, index, unit)
    else:
        for unit in units:
            if cancelled():
                apply(state, CancelRequested())
                return False
            _run_target(plan, state, index, unit, review)
            _choose(plan, state, index, unit)  # before the next check, so a completed choice survives cancellation
    return True


# ---------------------------------------------------------------- execution frame and cancellation


class CancelToken:
    """Synchronous cancellation request, settable from any thread; an outer frame's cancel reaches nested runs."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._follows: tuple[CancelToken, ...] = ()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set() or any(t.cancelled for t in self._follows)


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
