# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private producer-outcome links. Host arguments never become ordinary graph artifacts."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from enum import StrEnum
from inspect import signature
from types import FunctionType, MappingProxyType, MethodType
from typing import TYPE_CHECKING, Any, Generic, TypeAlias, TypeVar

from anonymizer.engine.graph_core.authoring import Operation
from anonymizer.engine.graph_core.public_kernel import GraphRejection

if TYPE_CHECKING:
    from anonymizer.engine.graph_core.authoring import Datum
    from anonymizer.engine.graph_core.kernel import KPlan

T = TypeVar("T")
R = TypeVar("R")
ProducerOutcomes: TypeAlias = Mapping["Datum", T]
OutcomeErrorHandler: TypeAlias = Callable[[int, int, Exception], None]


class OutcomeRuntimeError(RuntimeError):
    """A payload-free failure of private argument reduction or publication."""


class OutcomeCoverage(StrEnum):
    """The producer's declared population, independent of when its ordinary output is accepted."""

    RETURNED = "returned"


@dataclass(frozen=True, eq=False)
class OutcomePort(Generic[T]):
    """An identity for one phase producer's host values. ``freeze`` must return a stable value.

    Omit ``freeze`` for immutable values. The graph freezes the collection itself, not arbitrary user objects.
    """

    name: str
    coverage: OutcomeCoverage  # A declaration only: nothing reads it yet.
    freeze: Callable[[T], T] | None = field(default=None, repr=False)
    check: Callable[[object], bool] | None = field(default=None, repr=False)


@dataclass(frozen=True, eq=False)
class OutcomeProjection(Generic[T, R]):
    """A local reduction of a complete collection. Its result is shared by identity within one execution."""

    port: OutcomePort[T]
    reduce_fn: Callable[[ProducerOutcomes[T]], R] = field(repr=False)


@dataclass(frozen=True)
class OutcomeNeed(Generic[T]):
    """An explicit port or projection and the coverage its reader requires."""

    source: OutcomePort[T] | OutcomeProjection[Any, T]
    coverage: OutcomeCoverage  # A declaration only: nothing reads it yet.

    @property
    def port(self) -> OutcomePort[Any]:
        return self.source.port if isinstance(self.source, OutcomeProjection) else self.source


@dataclass(frozen=True)
class ProducedOutcome(Generic[T]):
    """A returned outcome plus the ordinary entry, which can subsequently be refused or fail review."""

    output: Any = field(repr=False)
    value: T = field(repr=False)


@dataclass(frozen=True)
class _LinkedOperation(Operation):
    # Constructed only through the private helpers; the public Operation signature is unchanged.
    outcome_port: OutcomePort[Any] | None = field(default=None, repr=False)
    outcome_needs: tuple[tuple[str, OutcomeNeed[Any]], ...] = field(default=(), repr=False)


def _linked(operation: Operation) -> _LinkedOperation:
    if isinstance(operation, _LinkedOperation):
        return operation
    return _LinkedOperation(**{item.name: getattr(operation, item.name) for item in fields(Operation)})


def produce_outcomes(operation: Operation, port: OutcomePort[T]) -> Operation:
    """Declare a phase producer; every returned ordinary entry must be wrapped in ``ProducedOutcome``."""
    linked = _linked(operation)
    if linked.outcome_port is not None:
        raise GraphRejection("outcome_producer_already_declared", operation.name)
    return replace(linked, outcome_port=port)


def consume_outcomes(operation: Operation, **needs: OutcomeNeed[Any]) -> Operation:
    """Declare host keyword arguments. Phase callbacks get one value per argument, like target callbacks."""
    linked = _linked(operation)
    if duplicates := needs.keys() & dict(linked.outcome_needs).keys():
        raise GraphRejection("outcome_argument_collision", f"{operation.name}.{min(duplicates)}")
    return replace(linked, outcome_needs=(*linked.outcome_needs, *needs.items()))


@dataclass(frozen=True)
class _OutcomeRead:
    argument: str
    producer: int
    projection: OutcomeProjection[Any, Any] | None = None


@dataclass(frozen=True)
class OutcomeLinks:
    """Prepared topology only, with concrete producing node indices and no execution values."""

    producers: Mapping[int, OutcomePort[Any]]
    reads: Mapping[int, tuple[_OutcomeRead, ...]]
    needed: frozenset[int]


def link_outcomes(
    operations: tuple[tuple[str, Operation], ...], plan: KPlan, repair_nodes: frozenset[int]
) -> OutcomeLinks | None:
    """Resolve exact port identity after normal graph lowering, before any provider or callback runs."""
    ports: dict[OutcomePort[Any], int] = {}
    linked: dict[int, _LinkedOperation] = {}
    for index, (name, operation) in enumerate(operations):
        if not isinstance(operation, _LinkedOperation):
            continue
        linked[index] = operation
        node = plan.nodes[index]
        if node.arms or node.choices or index in repair_nodes:
            raise GraphRejection("outcome_topology_unsupported", name)
        if (port := operation.outcome_port) is None:
            continue
        if operation.scope != "phase_scoped" or operation.is_verifier:
            raise GraphRejection("outcome_producer_scope", name)
        if port in ports:
            raise GraphRejection("outcome_producer_ambiguous", f"{port.name}: {operations[ports[port]][0]}, {name}")
        ports[port] = index
    if not linked:
        return None

    readers: dict[int, tuple[_OutcomeRead, ...]] = {}
    needed: set[int] = set()
    for index, operation in linked.items():
        reads = []
        for argument, requirement in operation.outcome_needs:
            label = f"{operations[index][0]}.{argument}"
            if argument in operation.inputs:
                raise GraphRejection("outcome_argument_collision", label)
            port = requirement.port
            if (producer := ports.get(port)) is None:
                raise GraphRejection("outcome_producer_missing", f"{label}: {port.name}")
            if producer >= index:
                raise GraphRejection("outcome_producer_order", f"{label}: {operations[producer][0]}")
            projection = requirement.source if isinstance(requirement.source, OutcomeProjection) else None
            reads.append(_OutcomeRead(argument, producer, projection))
            needed.add(producer)
        if reads:
            _check_arguments(operations[index][0], operation)
            readers[index] = tuple(reads)
    return OutcomeLinks(
        MappingProxyType({index: port for port, index in ports.items()}), MappingProxyType(readers), frozenset(needed)
    )


def _check_arguments(name: str, operation: _LinkedOperation) -> None:
    # Linked callbacks are internal Python functions. Do not inspect arbitrary callable instances at prepare.
    if not isinstance(operation.fn, (FunctionType, MethodType)):
        raise GraphRejection("outcome_callback_signature", name)
    names = (*operation.inputs, *(arg for arg, _ in operation.outcome_needs))
    try:
        signature(operation.fn, follow_wrapped=False, eval_str=False).bind(**dict.fromkeys(names))
    except (ValueError, TypeError) as exc:
        raise GraphRejection("outcome_callback_signature", f"{name}: {exc}") from None


@dataclass(frozen=True)
class _ProjectionFailed:
    cause: str


class OutcomeRun:
    """Synchronous, execution-local bridge between host links and the kernel's callback dispatch."""

    def __init__(
        self, links: OutcomeLinks, targets: tuple[Datum, ...], on_error: OutcomeErrorHandler | None = None
    ) -> None:
        self._links = links
        self._targets = targets
        self._on_error = on_error
        self._collections: dict[int, ProducerOutcomes[Any]] = {}
        self._projections: dict[OutcomeProjection[Any, Any], Any] = {}

    def inputs(self, node: int) -> dict[str, Any]:
        return {read.argument: self._value(read) for read in self._links.reads.get(node, ())}

    def _value(self, read: _OutcomeRead) -> Any:
        outcomes = self._collections.get(read.producer)
        if outcomes is None:
            raise OutcomeRuntimeError("producer outcomes unavailable")
        projection = read.projection
        if projection is None:
            return outcomes
        if projection not in self._projections:
            try:
                self._projections[projection] = projection.reduce_fn(outcomes)
            except Exception as exc:
                # Keep only the cause's type name: its message or traceback can hold host values.
                self._projections[projection] = _ProjectionFailed(type(exc).__name__)
        result = self._projections[projection]
        if isinstance(result, _ProjectionFailed):
            raise OutcomeRuntimeError(f"outcome projection failed: {result.cause}")
        return result

    def publication(self, node: int, units: Sequence[int], raw: Sequence[Any]) -> Sequence[Any]:
        if (port := self._links.producers.get(node)) is None:
            return raw
        collect = node in self._links.needed
        outcomes: dict[Datum, Any] = {}
        outputs = []
        for unit, entry in zip(units, raw):
            if isinstance(entry, ProducedOutcome):
                if collect:
                    try:
                        value = port.freeze(entry.value) if port.freeze is not None else entry.value
                        valid = port.check(value) if port.check is not None else True
                    except Exception:
                        raise OutcomeRuntimeError("producer outcome freezing or validation failed") from None
                    if not valid:
                        raise OutcomeRuntimeError("producer outcome has the wrong kind")
                    outcomes[self._targets[unit]] = value
                outputs.append(entry.output)
            elif entry is None or isinstance(entry, Exception):
                outputs.append(entry)
            else:
                raise OutcomeRuntimeError("producer outcome wrapper required")
        if collect:
            self._collections[node] = MappingProxyType(outcomes)
        return outputs

    def error(self, node: int, unit: int, error: Exception) -> Exception | None:
        if node not in self._links.producers and node not in self._links.reads:
            return error
        # A traceback or callback-defined exception can retain host values. The facade can still handle it
        # synchronously outside the result, preserving the existing exception identity for callbacks.
        if self._on_error is not None:
            if isinstance(error, OutcomeRuntimeError):
                error = OutcomeRuntimeError(*error.args)
            self._on_error(node, unit, error)
        return None

    def clear(self) -> None:
        self._collections.clear()
        self._projections.clear()
        self._on_error = None
