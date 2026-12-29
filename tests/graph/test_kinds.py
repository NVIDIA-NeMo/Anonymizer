# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A registered name has one definition throughout its lifetime."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

import anonymizer.graph as g


def test_a_kind_has_one_definition() -> None:
    def positive(n: int) -> bool:
        return n > 0

    kind = g.register_kind("positive-count", int, positive)
    assert isinstance(kind, g.Kind) and kind.type_ is int
    assert g.register_kind(kind.name, int, positive) is kind
    for replacement in (
        lambda: g.register_kind(kind.name, str),
        lambda: g.register_kind(kind.name, int),
        lambda: g.register_kind(kind.name, int, positive, measure=abs),
        lambda: g.register_kind(kind.name, int, positive, copy=int),
        lambda: g.register_kind("count", int, positive),
    ):
        with pytest.raises(g.GraphRejection) as info:
            replacement()
        assert info.value.code == "kind_conflict"


def test_the_same_code_with_different_bound_values_conflicts() -> None:
    def validator(limit: int) -> Callable[[int], bool]:
        return lambda value: value > limit

    g.register_kind("bounded-count", int, validator(1))
    with pytest.raises(g.GraphRejection, match="kind_conflict"):
        g.register_kind("bounded-count", int, validator(5))


def test_repeated_stateless_definition_returns_the_same_handle() -> None:
    def declare() -> g.Kind[int]:
        return g.register_kind("stateless-count", int, lambda value: value >= 0)

    assert declare() is declare()


@pytest.mark.parametrize("bad", [{"type_": Any}, {"check": 7}, {"measure": 7}, {"copy": 7}])
def test_invalid_definitions_do_not_reserve_a_name(bad: dict[str, Any]) -> None:
    options: dict[str, Any] = {"type_": int, **bad}
    with pytest.raises(g.GraphRejection, match="invalid_kind"):
        g.register_kind("valid-after-rejection", **options)
    assert g.register_kind("valid-after-rejection", float).type_ is float


def test_non_runtime_typing_classes_are_rejected_before_registration() -> None:
    from typing import Protocol, TypedDict, runtime_checkable

    class Input(TypedDict):
        text: str

    class Surface(Protocol):
        def upper(self) -> str: ...

    for cls in (Input, Surface):
        with pytest.raises(g.GraphRejection, match="invalid_kind"):
            g.register_kind("runtime-surface", cls)
    assert g.register_kind("runtime-surface", runtime_checkable(Surface)).type_ is Surface
