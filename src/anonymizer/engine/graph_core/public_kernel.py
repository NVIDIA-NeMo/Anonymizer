# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The kernel names ``anonymizer.graph`` exposes: the typed rejection, the artifact-kind registry and the
cancellation token. Everything else in the kernel is internal (``kernel``, ``K``-prefixed types)."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Self


class GraphRejection(ValueError):
    """Typed rejection raised before any callback runs. Not an ``AnonymizerError``.

    Every rejection is a ``ValueError``. A rejection whose code is in ``_TYPE_ERROR_CODES`` is also a ``TypeError``.
    A code is listed there only if every site that raises it rejects a caller value for its Python type.
    """

    def __new__(cls, code: str, *args: Any, **kwargs: Any) -> Self:
        return super().__new__(_TypeRejection if cls is GraphRejection and code in _TYPE_ERROR_CODES else cls)  # ty: ignore[invalid-explicit-return]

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
