# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Views of one long Record text: the split, the cut-edge filter and the overlap merge.

A view is a contiguous range of the Record text that one detector call reads. Each view also owns a range: the owned
ranges partition the text, and the text a view reads outside its owned range is its overlap with its neighbours.

The contract:

- ``split_views`` depends only on the text and the two sizes. An owned range ends after a line end when one is near
  the nominal cut, else after whitespace, else on a grapheme-cluster edge (text with no whitespace, such as an unspaced
  script). An owned-range cut never falls inside a grapheme cluster; a read edge can. A view's read range is its owned
  range plus up to ``overlap_chars`` on each side, at most ``max_chars`` long unless one grapheme cluster is longer than
  the room left.
- ``shift_view_entities`` moves a view's spans to Record offsets and drops each span that touches an edge of the read
  range that is not an edge of the text: the value may be cut in half there, and the neighbouring view reads it whole
  when the value is shorter than twice the overlap (a value of twice the overlap or more can be dropped by both views,
  and any value touching a cut is lost with overlap 0).
- ``merge_view_entities`` joins the per-view lists; the same span with the same label from two views is kept once,
  with the higher score, among the items the detector backend would accept.

Everything here is pure; no model is called.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import regex

from anonymizer.engine.detection.backend import screen_raw_entity
from anonymizer.engine.detection.detector_reply import validate_detector_reply
from anonymizer.folds import label_key

_CUT_SEARCH_FRACTION = 0.2
_OVERLAP_DIVISOR = 10
_GRAPHEME = regex.compile(r"\X")
_INLINE_WHITESPACE = frozenset(" \t")


@dataclass(frozen=True)
class ViewRange:
    """One view of a Record text, in Record offsets (half-open)."""

    index: int
    read_start: int
    read_end: int
    own_start: int
    own_end: int


def _cluster_edges(text: str, start: int, stop: int) -> list[int]:
    """Grapheme-cluster edges in ``(start, stop]``, scanning from ``start``, which must be an edge."""
    edges: list[int] = []
    for match in _GRAPHEME.finditer(text, pos=start):
        edge = match.end()
        if edge > stop:
            if not edges:
                edges.append(edge)  # One cluster longer than the room left is kept whole.
            break
        edges.append(edge)
    return edges


def _cut_point(text: str, own_start: int, nominal: int, lowest: int) -> int:
    """The owned-range end at or before ``nominal``: after a line end if one is near, else after whitespace, else on
    the last grapheme-cluster edge, so an owned-range cut never splits a cluster."""
    edges = _cluster_edges(text, own_start, nominal)
    near = [edge for edge in edges if edge >= lowest]
    for separators in ("\n", _INLINE_WHITESPACE):
        for edge in reversed(near):
            if text[edge - 1] in separators:
                return edge
    return edges[-1]


def split_views(text: str, *, max_chars: int, overlap_chars: int) -> list[ViewRange]:
    """Cut ``text`` into views whose read range is at most ``max_chars`` long.

    The owned ranges partition ``[0, len(text))``. A view reads its owned range plus up to ``overlap_chars`` on each
    side. A text at or under ``max_chars``, or a ``max_chars`` of 0, is one view of the whole text.
    """
    length = len(text)
    if max_chars <= 0 or length <= max_chars:
        return [ViewRange(index=0, read_start=0, read_end=length, own_start=0, own_end=length)]
    if overlap_chars < 0 or overlap_chars * 2 >= max_chars:
        raise ValueError(
            f"view overlap must be non-negative and less than half the view size, got overlap_chars={overlap_chars!r}"
            f" for max_chars={max_chars!r}"
        )
    own_chars = max_chars - 2 * overlap_chars
    views: list[ViewRange] = []
    own_start = 0
    while own_start < length:
        # The first view has no left overlap, so its owned range may use that room.
        budget = own_chars + (overlap_chars if own_start == 0 else 0)
        nominal = own_start + budget
        if nominal >= length:
            own_end = length
        else:
            own_end = _cut_point(text, own_start, nominal, nominal - int(budget * _CUT_SEARCH_FRACTION))
        views.append(
            ViewRange(
                index=len(views),
                read_start=max(0, own_start - overlap_chars),
                read_end=min(length, own_end + overlap_chars),
                own_start=own_start,
                own_end=own_end,
            )
        )
        own_start = own_end
    return views


def touches_cut_edge(view: ViewRange, start: int, end: int, *, text_length: int) -> bool:
    """Whether the Record span ``[start, end)`` reaches an edge of the view's read range that is not a text edge.

    Such a span may be a value cut in half; the neighbouring view reads it whole when the value is shorter than twice
    the overlap (a value of twice the overlap or more can be dropped by both views, and any value touching a cut is
    lost with overlap 0). A read edge, unlike an owned-range cut, can fall inside a grapheme cluster.
    """
    return (start <= view.read_start and view.read_start > 0) or (end >= view.read_end and view.read_end < text_length)


def shift_view_entities(
    view: ViewRange, entities: Iterable[dict[str, Any]], *, text_length: int
) -> tuple[list[dict[str, Any]], int]:
    """A view's entities at Record offsets, and how many were dropped at a cut edge.

    Entity offsets are relative to the view's read range. An entity without integer ``start`` and ``end`` is skipped;
    one that ends past the read range raises, since the detector was not reading that text.
    """
    shifted: list[dict[str, Any]] = []
    dropped = 0
    for entity in entities:
        start, end = entity.get("start"), entity.get("end")
        if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, int) or not isinstance(end, int):
            continue
        record_start, record_end = start + view.read_start, end + view.read_start
        if record_end > view.read_end:
            raise ValueError(
                f"Detector entity span [{start}, {end}) ends past view {view.index} of length "
                f"{view.read_end - view.read_start}"
            )
        if touches_cut_edge(view, record_start, record_end, text_length=text_length):
            dropped += 1
            continue
        shifted.append({**entity, "start": record_start, "end": record_end})
    return shifted, dropped


def merge_view_entities(
    per_view: Sequence[Sequence[dict[str, Any]]], *, text: str, support: list[list[int]] | None = None
) -> tuple[list[dict[str, Any]], int]:
    """One list at Record offsets, sorted by span then label, and how many overlap duplicates were folded.

    Each entity is first screened against the Record ``text`` by ``screen_raw_entity``, the detector backend's own
    rule: one the backend would skip (blank text or label) is dropped here, so it cannot outrank a usable duplicate,
    and one whose text does not match its source span raises whatever its score. Two entities are duplicates when
    they have the same span and the same label (compared case-insensitively); the one with the higher score is kept,
    the earlier view on a tie. Different labels on one span are both kept.
    """
    best: dict[tuple[int, int, str], dict[str, Any]] = {}
    duplicates = 0
    origins: dict[tuple[int, int, str], set[int]] = {}
    for view_index, entities in enumerate(per_view):
        for entity in entities:
            if screen_raw_entity(entity, text) is None:
                continue
            key = (entity["start"], entity["end"], label_key(str(entity.get("label", ""))))
            origins.setdefault(key, set()).add(view_index)
            held = best.get(key)
            if held is None:
                best[key] = entity
                continue
            duplicates += 1
            if _score(entity) > _score(held):
                best[key] = entity
    keys = sorted(best)
    if support is not None:
        support.extend([] for _ in per_view)
        for index, key in enumerate(keys):
            for view_index in origins[key]:
                support[view_index].append(index)
    return [best[key] for key in keys], duplicates


def _score(entity: dict[str, Any]) -> float:
    score = entity.get("score")
    return float(score) if isinstance(score, (int, float)) and not isinstance(score, bool) else float("-inf")


def view_overlap_chars(view_chars: int) -> int:
    """The overlap for a view size: a tenth of it, rounded up.

    Guarantee: a value shorter than a fifth of the view size is shorter than twice the overlap, so at least one view
    reads it whole (see ``shift_view_entities``). Twice the overlap stays under the size for every size of 20 or more.
    """
    return -(-view_chars // _OVERLAP_DIVISOR)


def parse_raw_entities(raw_output: object) -> list[dict[str, Any]]:
    """The entity dicts of one detector reply; a reply that is not the expected JSON raises so the view can be retried."""
    return validate_detector_reply(raw_output)
