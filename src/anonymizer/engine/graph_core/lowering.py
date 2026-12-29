# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Declaration checks and expansion into kernel nodes."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import partial
from types import MappingProxyType
from typing import Any, NamedTuple, TypeAlias, cast

from anonymizer.engine.graph_core.kernel import KBranch, KNode, KScope
from anonymizer.engine.graph_core.ports import RECORD, REMAINING, Ports, _names
from anonymizer.engine.graph_core.steps import Branch, Operation, Repair, Workflow

_Flattened: TypeAlias = tuple[tuple[str, Operation], ...]
"""A workflow's operations as ``Workflow.flatten`` gives them: ``(flattened name, operation)`` in node order."""
_Arms: TypeAlias = tuple[tuple[str, Workflow], ...]
"""A Branch's arms as stored: ``(arm key, workflow)`` in declared order."""


class _RepairRecord(NamedTuple):
    """One lowered Repair: its full name, its bound, the first node of each repair round (iterations 1 and later)
    and round 0's first node (dispatched only for a target that enters the loop)."""

    name: str
    max_iterations: int
    rounds: tuple[int, ...]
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


def _arms(b: Branch) -> _Arms:
    return cast(_Arms, b.arms)


@dataclass
class _Lowered:
    """What lowering records beside the kernel items: a ``LoweredNode`` per node, and per Repair its record."""

    nodes: list[LoweredNode] = field(default_factory=list)
    repairs: list[_RepairRecord] = field(default_factory=list)

    def node(self, name: str, op: Operation, iteration: int, repair: str | None, remaining: int | None = None) -> KNode:
        self.nodes.append(LoweredNode(len(self.nodes), name, op, iteration, repair))
        inputs = {p.name: p.kind.name for p in op.inputs}
        impl = op.fn
        if remaining is not None and REMAINING in op.inputs:
            del inputs[REMAINING.name]
            if op.scope == "phase_scoped":
                # A remaining-only callback still needs the ready batch size. Use a reserved, text-free
                # seed for cardinality and remove it before invoking the caller.
                count_only = not inputs
                if count_only:
                    inputs[RECORD.name] = RECORD.kind.name

                def batch(**kwargs: Any) -> Any:
                    count = len(next(iter(kwargs.values())))
                    if count_only:
                        del kwargs[RECORD.name]
                    return op.fn(**kwargs, remaining=(remaining,) * count)

                impl = batch
            else:
                impl = partial(op.fn, remaining=remaining)

        outputs = MappingProxyType({p.name: p.kind.name for p in op.outputs})
        return KNode(name, MappingProxyType(inputs), outputs, impl, op.scope)


class _Declared(NamedTuple):
    """What the declared tree says before expansion."""

    size: int  # the number of operations it flattens to
    requires: tuple[str, ...]  # nested workflows' requirements, in declared order, each nested after its outer
    annotates: bool  # some nested workflow's release is not "protected"


def _declared_ports(step: Operation | Workflow | Branch | Repair, prefix: str = "") -> Iterator[tuple[str, Ports]]:
    """Visit declarations once, including Repair bodies and selectors omitted by a zero iteration limit."""
    path = prefix + step.name
    if isinstance(step, Operation):
        yield path, (*step.inputs, *step.outputs, *step.subject)
    elif isinstance(step, Workflow):
        for child in step.steps:
            yield from _declared_ports(child, path + "/")
    elif isinstance(step, Branch):
        yield path, step.outputs
        yield from _declared_ports(step.select, path + "/")
        for key, arm in _arms(step):
            for child in arm.steps:
                yield from _declared_ports(child, f"{path}/{key}/")
    else:
        yield path, (REMAINING,) if step.findings is None else (step.findings, REMAINING)
        for child in (step.evaluate, step.decide, step.body):
            yield from _declared_ports(child, path + "/")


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
            # Per repair, count the body, evaluation and the previous round’s decision.
            size += ev + step.max_iterations * (inner[0].size + ev + 1)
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
    remaining: int | None = None,
) -> tuple[KNode | KBranch | KScope, ...]:
    """Kernel items in the order and with the names of ``Workflow.flatten``."""
    out: list[KNode | KBranch | KScope] = []
    for step in steps:
        if isinstance(step, Workflow):
            out.extend(_lower(step.steps, f"{prefix}{step.name}/", acc, iteration, repair, remaining))
        elif isinstance(step, Branch):
            select = acc.node(f"{prefix}{step.name}/{step.select.name}", step.select, iteration, repair, remaining)
            arms = tuple(
                (key, _lower(arm.steps, f"{prefix}{step.name}/{key}/", acc, iteration, repair, remaining))
                for key, arm in _arms(step)
            )
            out.append(KBranch(select, arms, _names(step.outputs)))
        elif isinstance(step, Repair):
            out.extend(_lower_repair(step, prefix, acc))
        else:
            out.append(acc.node(f"{prefix}{step.name}", step, iteration, repair, remaining))
    return tuple(out)


def _lower_repair(r: Repair, prefix: str, acc: _Lowered) -> list[KNode | KBranch | KScope]:
    """One round per iteration; each round but the last ends in a branch on ``decide``: ``pass`` (empty) or
    ``repair`` (the next round). Only ``text`` and any declared ``findings`` leave each branch, and the whole loop is one scope, so
    nothing else any round produces (round 0 included) is bound after it."""
    rounds: list[int] = []
    outputs = ("text",) if r.findings is None else ("text", r.findings.name)
    name = f"{prefix}{r.name}"

    def round_(i: int) -> list[KNode | KBranch | KScope]:
        at = f"{prefix}{r.name}/{i}/"
        items: list[KNode | KBranch | KScope] = []
        if i:
            rounds.append(len(acc.nodes))
            items.extend(_lower(r.body.steps, at, acc, i, name, r.max_iterations - i))
        if isinstance(r.evaluate, Workflow):
            items.extend(_lower(r.evaluate.steps, at, acc, i, name))
        else:
            items.append(acc.node(f"{at}{r.evaluate.name}", r.evaluate, i, name))
        if i < r.max_iterations:
            decide = acc.node(f"{at}{r.decide.name}", r.decide, i, name)
            arms = (("pass", ()), ("repair", tuple(round_(i + 1))))
            items.append(KBranch(decide, arms, outputs))
        return items

    start = len(acc.nodes)  # round 0's first node: dispatched only for a target that enters the loop
    items = round_(0)
    acc.repairs.append(_RepairRecord(name, r.max_iterations, tuple(rounds), start))
    return [KScope(tuple(items), outputs)]
