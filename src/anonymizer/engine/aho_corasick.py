# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Aho-Corasick: every occurrence of many needles in one pass over a text.

Code points are compared as given: nothing is normalized, and a caller applies its own word and cluster rules to the
starts this module yields. Standard library only, with no ``anonymizer`` imports.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator


class Automaton:
    """The trie of ``needles`` with failure links; ``starts`` walks a text once.

    A needle given twice is reported under each of its indexes. An empty needle is never reported.
    """

    __slots__ = ("_fail", "_goto", "_out", "_sizes")

    def __init__(self, needles: Iterable[str]) -> None:
        goto: list[dict[str, int]] = [{}]
        out: list[tuple[int, ...]] = [()]
        sizes: list[int] = []
        for index, needle in enumerate(needles):
            sizes.append(len(needle))
            if not needle:
                continue
            node = 0
            for char in needle:
                nxt = goto[node].get(char)
                if nxt is None:
                    nxt = len(goto)
                    goto[node][char] = nxt
                    goto.append({})
                    out.append(())
                node = nxt
            out[node] = (*out[node], index)
        fail = [0] * len(goto)
        queue = deque(goto[0].values())
        while queue:
            node = queue.popleft()
            for char, child in goto[node].items():
                queue.append(child)
                back = fail[node]
                while back and char not in goto[back]:
                    back = fail[back]
                target = goto[back].get(char, 0)
                fail[child] = target if target != child else 0
                out[child] = out[child] + out[fail[child]]
        self._goto = goto
        self._fail = fail
        self._out = out
        self._sizes = sizes

    def starts(self, text: str) -> Iterator[tuple[int, int]]:
        """Every ``(start, needle index)`` of a needle in ``text``, overlapping occurrences included, in order of the
        occurrence's end; occurrences that end together come longest first."""
        goto, fail, out, sizes = self._goto, self._fail, self._out, self._sizes
        node = 0
        for end, char in enumerate(text, 1):
            while node and char not in goto[node]:
                node = fail[node]
            node = goto[node].get(char, 0)
            for index in out[node]:
                yield end - sizes[index], index
