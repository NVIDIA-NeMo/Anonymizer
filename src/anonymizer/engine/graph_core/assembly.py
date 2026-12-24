# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Assembly of available output from caller-specified parts and regions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import SupportsIndex

from anonymizer.engine.graph_core.public_kernel import GraphRejection
from anonymizer.engine.graph_core.values import Datum


class Assembly(ABC):
    """Compose graph results using only candidates admitted by the result's availability check."""

    @abstractmethod
    def _available(self, target: Datum) -> str: ...

    def compose(self, parts: Sequence[Datum]) -> str:
        """Caller-authored composition: the candidate texts of ``parts`` in the caller's order, any subset.

        A listed part that did not succeed with an available candidate is rejected as ``unavailable_input``, never
        dropped.
        """
        return "".join(self._available(d) for d in parts)

    def reconstruct(self, parts: Sequence[Datum], source: Mapping[Datum, int]) -> str:
        """Source reconstruction: the candidate texts of ``parts`` in the order of their ``source`` positions.

        Every part must be in ``source`` (``not_in_source``), at most one part may take a position
        (``conflicting_position``) and every position in ``source`` must be taken (``missing_source_part``).
        """
        taken: dict[int, Datum] = {}
        for d in parts:
            if d not in source:
                raise GraphRejection("not_in_source")
            if taken.setdefault(source[d], d) != d:  # equal datums are one part, whatever the object
                raise GraphRejection("conflicting_position", str(source[d]))
        if missing := set(source.values()) - set(taken):
            raise GraphRejection("missing_source_part", str(min(missing)))
        return self.compose([taken[i] for i in sorted(taken)])

    def assemble_regions(self, source: str, regions: Sequence[tuple[int, int, Datum]]) -> str:
        """Region assembly: ``source`` with each ``(start, end, target)`` range replaced by that target's candidate.

        Ranges index the original ``source`` whatever the replacement lengths; text outside them is kept. A range
        outside ``source`` or with a bound that is not an integer (``region_out_of_bounds``, checked for every range
        first), or one that the range before it does not precede (``overlapping_region``), is rejected, and a target
        without an available candidate is ``unavailable_input``, never filled with source text. An empty range may
        touch another or share its point with one; ranges sorted equal keep the order given. This is the rule of
        ``anonymizer.engine.edits``, written here because the graph package imports nothing outside itself.
        """
        regions = tuple(regions)  # read once: an iterator would be spent by the bounds check
        for start, end, _ in regions:
            if any(isinstance(b, bool) or not isinstance(b, SupportsIndex) for b in (start, end)):
                raise GraphRejection("region_out_of_bounds", f"{start}:{end}")
        out, at = [], 0
        for start, end, d in sorted(regions, key=lambda r: (r[0], r[1])):
            if not 0 <= start <= end <= len(source):
                raise GraphRejection("region_out_of_bounds", f"{start}:{end}")
            if start < at:
                raise GraphRejection("overlapping_region", f"{start}:{end}")
            out += [source[at:start], d]
            at = end
        return "".join(x if isinstance(x, str) else self._available(x) for x in [*out, source[at:]])
