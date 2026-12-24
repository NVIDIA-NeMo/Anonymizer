# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed input and output declarations shared by authoring, lowering and result reads."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import Any, Generic, TypeVar

from anonymizer.engine.graph_core.public_kernel import GraphRejection, Kind, kind, register_kind
from anonymizer.engine.graph_core.session import DECISIONS as DECISION_KIND
from anonymizer.engine.graph_core.session import SESSION_VIEW, Decision
from anonymizer.engine.graph_core.values import TEXT_KIND, ContextItem, Datum, Identity, Mention, RecordRef
from anonymizer.engine.graph_core.verdicts import Assessment, Assessor

T = TypeVar("T")


@dataclass(frozen=True)
class OperationIO(Generic[T]):
    """A named input or output of an operation. The name is also the callback keyword."""

    name: str
    kind: Kind[T]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or not isinstance(self.kind, Kind):
            raise GraphRejection("io_not_handle")
        if kind(self.kind.name).handle != self.kind:
            raise GraphRejection("kind_conflict", self.kind.name)


def context_of(item: Kind[T]) -> OperationIO[tuple[ContextItem[T], ...]]:
    """Declare a context input for one registered item kind."""
    if not isinstance(item, Kind):
        raise GraphRejection("invalid_kind")
    if kind(item.name).handle != item:
        raise GraphRejection("kind_conflict", item.name)
    return _context_handle(item.name)


@cache
def _context_handle(name: str) -> OperationIO[tuple[ContextItem[Any], ...]]:
    return OperationIO("context", register_kind(f"context[{name}]", tuple))


TEXT = OperationIO("text", TEXT_KIND)
SOURCE = OperationIO("source", TEXT_KIND)
MENTIONS: OperationIO[tuple[Mention, ...]] = OperationIO("mentions", register_kind("mentions", tuple))
CONTEXT = context_of(TEXT_KIND)
TARGET = OperationIO("target", register_kind("datum", Datum))
SESSION = OperationIO("session", SESSION_VIEW)
IDENTITIES: OperationIO[tuple[Identity, ...]] = OperationIO(
    "identities", register_kind("identities", tuple, lambda v: all(isinstance(i, Identity) for i in v))
)
RECORD = OperationIO("record", register_kind("record", RecordRef))
DECISIONS: OperationIO[tuple[Decision, ...]] = OperationIO("decisions", DECISION_KIND)
ARM = OperationIO("arm", register_kind("arm", str))
REMAINING = OperationIO("remaining", register_kind("count", int, lambda v: type(v) is int))
ASSESSMENT = OperationIO("assessment", register_kind("assessment", Assessment))
ASSESS = OperationIO("assess", register_kind("assessor", Assessor))

Ports = tuple[OperationIO[Any], ...]


def _ports(ports: Ports, field: str) -> Ports:
    if not isinstance(ports, tuple) or not all(isinstance(h, OperationIO) for h in ports):
        raise GraphRejection("io_not_handle", field)
    if len({h.name for h in ports}) != len(ports):
        raise GraphRejection("duplicate_io", field)
    return ports


def _names(ports: Ports) -> tuple[str, ...]:
    return tuple(h.name for h in ports)
