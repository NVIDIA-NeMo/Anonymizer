# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Connected components of overlapping membership sets."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence
from typing import TypeVar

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
