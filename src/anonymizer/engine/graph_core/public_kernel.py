# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The kernel names ``anonymizer.graph`` exposes: the typed rejection, the artifact-kind registry and the
cancellation token. Everything else in the kernel is internal (``kernel``, ``K``-prefixed types)."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from types import FunctionType
from typing import Any, Generic, Self, TypeVar, is_typeddict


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


T = TypeVar("T")


@dataclass(frozen=True)
class Kind(Generic[T]):
    """The registered name and runtime type of an operation value."""

    name: str
    type_: type[T]


@dataclass(frozen=True)
class _Definition:
    handle: Kind[Any]
    predicate: Callable[[Any], bool] | None
    measure: Callable[[Any], int | None] | None
    copy: Callable[[Any], Any] | None

    def check(self, value: Any) -> bool:
        return isinstance(value, self.handle.type_) and (self.predicate is None or self.predicate(value))


_KINDS: dict[str, _Definition] = {}
_KINDS_LOCK = threading.Lock()


def _same_definition(a: object, b: object) -> bool:
    """Recognize repeated evaluation of a function body only with the same captured environment."""
    if a is b:
        return True
    return (
        isinstance(a, FunctionType)
        and isinstance(b, FunctionType)
        and a.__code__ is b.__code__
        and a.__globals__ is b.__globals__
        and a.__defaults__ is b.__defaults__
        and a.__kwdefaults__ is b.__kwdefaults__
        and a.__closure__ is b.__closure__
    )


def register_kind(
    name: str,
    type_: type[T],
    check: Callable[[T], bool] | None = None,
    measure: Callable[[T], int | None] | None = None,
    copy: Callable[[T], T] | None = None,
) -> Kind[T]:
    """Define a value kind. Reusing the same runtime type and callables returns its existing handle."""
    if (
        not isinstance(name, str)
        or not name
        or not isinstance(type_, type)
        or type_ is Any
        or is_typeddict(type_)
        # Python 3.11's typing.is_typeddict misses the backport. Keep graph imports stdlib-only.
        or (type(type_).__module__ == "typing_extensions" and type(type_).__name__ == "_TypedDictMeta")
        or (getattr(type_, "_is_protocol", False) and not getattr(type_, "_is_runtime_protocol", False))
        or any(f is not None and not callable(f) for f in (check, measure, copy))
    ):
        raise GraphRejection("invalid_kind")
    with _KINDS_LOCK:
        existing = _KINDS.get(name)
        if existing is None:
            handle = Kind(name, type_)
            _KINDS[name] = _Definition(handle, check, measure, copy)
            return handle
        # Equal bytecode can have different globals, defaults or captured limits.
        if (
            existing.handle.type_ is not type_
            or not _same_definition(existing.predicate, check)
            or not _same_definition(existing.measure, measure)
            or not _same_definition(existing.copy, copy)
        ):
            raise GraphRejection("kind_conflict", name)
        return existing.handle


def kind(name: str) -> _Definition:
    found = _KINDS.get(name)
    if found is None:
        raise GraphRejection("unknown_kind", repr(name))
    return found


# ---------------------------------------------------------------- cancellation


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
