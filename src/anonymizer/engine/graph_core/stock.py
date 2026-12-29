# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Author additions to the SDK's stock bound workflows without exposing a second execution path."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from inspect import iscoroutinefunction
from types import MappingProxyType
from typing import Any, NoReturn, Protocol

from anonymizer.engine.graph_core.admission import Count, PreparedProtection
from anonymizer.engine.graph_core.authoring import (
    Dependency,
    Limits,
    Operation,
    ProtectionGraph,
    Record,
    Requests,
    Workflow,
)
from anonymizer.engine.graph_core.kernel import KSource
from anonymizer.engine.graph_core.ports import ASSESS, MENTIONS, SOURCE, TARGET, TEXT, Ports
from anonymizer.engine.graph_core.public_kernel import GraphRejection
from anonymizer.engine.graph_core.session import SessionMode


def unbound(**kwargs: Any) -> NoReturn:
    """Stand in for a runtime implementation during declaration-only admission."""
    raise RuntimeError("Stock declarations are executable only through the SDK.")


class _Stock(Protocol):
    def _extend(self, graph: ProtectionGraph, workflow: Workflow) -> Workflow: ...


@dataclass(frozen=True)
class StockStep:
    """A declared operation and its compiled reads. A source of None denotes a seed."""

    name: str
    inputs: Ports
    outputs: Ports
    scope: str
    requests: Requests
    checks: tuple[str, ...]
    subject: Ports
    after: tuple[str, ...]
    sources: Mapping[str, str | None]
    covers_final: bool


@dataclass(frozen=True)
class StockInspection:
    """Metadata from the admitted graph, without executable stock operations."""

    name: str
    steps: tuple[StockStep, ...]
    requires: tuple[str, ...]
    release: str
    limits: Limits
    dependencies: tuple[Dependency, ...]
    records: tuple[Record, ...]
    planned: Count
    session_mode: SessionMode
    reuses_observation: bool = False
    require_bound: bool = False


def _inspect(
    prepared: PreparedProtection, *, reuses_observation: bool = False, require_bound: bool = False
) -> StockInspection:
    steps = []
    for i, (name, operation) in enumerate(prepared.workflow.flatten()):
        sources = {}
        for port, source in prepared.plan.sources[i].items():
            # Stock declarations are straight-line workflows.
            if not isinstance(source, KSource):
                raise RuntimeError("Unexpected branch in a stock declaration.")
            sources[port] = prepared.names[source.node] if source.node is not None else None
        steps.append(
            StockStep(
                name,
                operation.inputs,
                operation.outputs,
                operation.scope,
                operation.requests,
                operation.checks,
                operation.subject,
                tuple(prepared.names[j] for j in sorted(prepared.plan.after[i])),
                MappingProxyType(sources),
                i in prepared.covering_verifiers,
            )
        )
    return StockInspection(
        prepared.workflow.name,
        tuple(steps),
        prepared.workflow.requires,
        prepared.workflow.release,
        prepared.limits,
        prepared.graph.dependencies,
        prepared.graph.records,
        prepared.planned_requests,
        prepared.session_mode,
        reuses_observation,
        require_bound,
    )


def _validate(operation: Operation) -> None:
    if (
        type(operation) is not Operation
        or not callable(operation.fn)
        or iscoroutinefunction(operation.fn)
        or iscoroutinefunction(getattr(operation.fn, "__call__", None))
        or not operation.is_verifier
        or operation.scope != "target"
        or TEXT not in operation.inputs
        or operation.subject != (TEXT,)
        or any(port not in (TEXT, SOURCE, TARGET, MENTIONS, ASSESS) for port in operation.inputs)
        or not operation.checks
        or any(type(check) is not str or not check.strip() for check in operation.checks)
        or type(operation.name) is not str
        or not operation.name.strip()
    ):
        raise GraphRejection("invalid_stock_verifier", "Expected a target verifier with checks about final text.")


def _extend(workflow: Workflow, verifiers: tuple[Operation, ...]) -> Workflow:
    if not verifiers:
        return workflow
    declared = workflow.flatten()
    names = {name for name, _ in declared}
    checks = {check for _, op in declared for check in op.checks}
    required = list(workflow.requires)
    for operation in verifiers:
        _validate(operation)
        if operation.name in names:
            raise GraphRejection("invalid_stock_verifier", "Duplicate operation name.")
        names.add(operation.name)
        for check in operation.checks:
            if check in checks:
                raise GraphRejection("invalid_stock_verifier", "Duplicate check name.")
            checks.add(check)
            required.append(check)
    return replace(workflow, steps=(*workflow.steps, *verifiers), requires=tuple(required))
