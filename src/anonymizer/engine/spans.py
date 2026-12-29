# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Character ranges: ``Span``, one half-open range ``[start, end)``, and ``Spans``, an ordered set of them.

Operators, each with one meaning:

- ``inner in span``: containment. ``inner`` (a ``Span``) lies inside ``span``, or ``inner`` (an ``int``) is a position
  in it.
- ``span in spans``: membership, an exact match of one of the set's spans. For coverage use ``spans.container_of``.
- ``a & b``: the characters two spans share, as a ``Span``, or ``None`` when they share none.
- ``a - b``: the characters of ``a`` outside ``b``, as ``Spans``.
- ``a < b``: sort order by start, then end. It is not the subset test.
- ``a.precedes(b)``: ``a`` ends at or before ``b`` starts, so the two apply in this order. Two edits conflict unless
  one precedes the other: an insertion (an empty span) stands beside another edit unless it lies strictly inside it.
- ``relation(a, b)``: how two spans lie, as one ``SpanRelation``.
- ``spans | other``: the spans of both sets.
- ``len(spans)``, iteration and indexing: the spans in order. A slice is a plain tuple.

``text[span.slice]`` is the text a span covers.

Every sort over spans is stable: items whose keys tie keep the order their producer gave. An ``Order`` names a sort
key and ends with ``position``, the input order, so the last tie rule is written. The edits layer uses ``BY_START``
and ``BY_START_END``; ``OUTER_FIRST`` (outer spans first) and ``CONTENT_ORDER`` (a tie on bounds broken by label, for
a caller that wants one output whatever order a producer lists its spans in) are provided for callers that need them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, ClassVar, Literal, Protocol, TypeVar

from anonymizer.config.entity_labels import normalize_entity_label
from anonymizer.engine.graph_core.span import Span as Span
from anonymizer.engine.graph_core.span import Spans as Spans
from anonymizer.engine.graph_core.span import straddlers as straddlers

_ItemT = TypeVar("_ItemT")
_RangedT = TypeVar("_RangedT", bound="_Ranged")


class SpanRelation(Enum):
    """How span ``a`` lies against span ``b``: exactly one leaf holds for every pair.

    Two spans are *disjoint* (they share no character; touching spans are disjoint) or *overlapping* (they share one,
    exactly ``Span.overlaps``). Overlapping spans are exactly one of *identical* (same start and end), *nested* (one
    contains the other and they are not identical) or *straddling* (each has characters outside the other).

    Leaves: ``PRECEDES`` and ``FOLLOWS`` (disjoint, ``a`` first or ``b`` first), ``IDENTICAL``, ``CONTAINS`` and
    ``INSIDE`` (nested, ``a`` outer or ``a`` inner), ``LEADS`` and ``TRAILS`` (straddling, ``a`` starts first or ``b``
    starts first).

    It is defined for non-empty spans only: ``relation`` raises ``ValueError`` for an empty span, which has no
    characters to share yet lies ``in`` a span around it. Edits keep their own rule for insertions
    (``Span.precedes``). For a disjoint pair, ``PRECEDES`` is exactly ``a.precedes(b)``.
    """

    PRECEDES = "precedes"
    FOLLOWS = "follows"
    IDENTICAL = "identical"
    CONTAINS = "contains"
    INSIDE = "inside"
    LEADS = "leads"
    TRAILS = "trails"

    @property
    def disjoint(self) -> bool:
        return self in (SpanRelation.PRECEDES, SpanRelation.FOLLOWS)

    @property
    def overlapping(self) -> bool:
        return not self.disjoint

    @property
    def nested(self) -> bool:
        return self in (SpanRelation.CONTAINS, SpanRelation.INSIDE)

    @property
    def straddling(self) -> bool:
        return self in (SpanRelation.LEADS, SpanRelation.TRAILS)


def relation(a: Span, b: Span) -> SpanRelation:
    """How ``a`` lies against ``b`` (see ``SpanRelation``); both must be non-empty."""
    if not (a.length and b.length):
        raise ValueError(f"relation is defined for non-empty spans, got {a!r} and {b!r}")
    if not a.overlaps(b):
        return SpanRelation.PRECEDES if a.precedes(b) else SpanRelation.FOLLOWS
    if a == b:
        return SpanRelation.IDENTICAL
    if b in a:
        return SpanRelation.CONTAINS
    if a in b:
        return SpanRelation.INSIDE
    return SpanRelation.LEADS if a.start < b.start else SpanRelation.TRAILS


def geometry_problem(noun: str, start: int, end: int, value: str | None = None, *, empty: bool = False) -> str:
    """The first rule a record's range breaks, as its validation message, or "": the end does not precede the start
    (``empty``) or the range holds at least one character, and a ``value`` fills it exactly."""
    if empty:
        if end < start:
            return f"{noun} end must not precede its start"
    elif end <= start:
        return f"{noun} must cover a non-empty span"
    if value is not None and len(value) != end - start:
        return f"{noun} value length must match its source bounds"
    return ""


class Positioned:
    """A record with ``start_position`` and ``end_position``: its ``span``, and the one geometry rule for a validator.

    It holds no fields, so a pydantic model or a dataclass keeps its own fields and key order. ``_noun`` names the
    record in messages; ``_empty`` allows an empty range.
    """

    __slots__ = ()
    _noun: ClassVar[str]
    _empty: ClassVar[bool] = False
    if TYPE_CHECKING:
        start_position: int
        end_position: int

    @property
    def span(self) -> Span:
        return Span(self.start_position, self.end_position)

    def _check_geometry(self, value: str | None = None) -> None:
        """Raise ``ValueError`` with ``geometry_problem``'s message when the range breaks the rule."""
        if problem := geometry_problem(self._noun, self.start_position, self.end_position, value, empty=self._empty):
            raise ValueError(problem)


class _Ranged(Protocol):
    @property
    def start_position(self) -> int: ...
    @property
    def end_position(self) -> int: ...


def within(length: int, records: Iterable[_RangedT]) -> Iterator[tuple[_RangedT, Span]]:
    """Each record whose range lies in a text of ``length`` (an empty range included), with its span, in input
    order; a record whose range does not is skipped."""
    return (
        (record, Span(record.start_position, record.end_position))
        for record in records
        if 0 <= record.start_position <= record.end_position <= length
    )


OrderField = Literal["start", "end", "-end", "label", "position"]


@dataclass(frozen=True, slots=True)
class Order:
    """A sort order over spans, as a value: the fields compared in turn, the last always ``position`` (input order).

    ``label`` compares labels by their key (``normalize_entity_label``).
    """

    fields: tuple[OrderField, ...]

    def __post_init__(self) -> None:
        if not self.fields or self.fields[-1] != "position" or "position" in self.fields[:-1]:
            raise ValueError(f"an Order ends with 'position' and names it once, got {self.fields}")
        if unknown := set(self.fields) - {"start", "end", "-end", "label", "position"}:
            raise ValueError(f"unknown Order fields {sorted(unknown)}")

    def key(self, span: Span, label: str, position: int) -> tuple[int | str, ...]:
        values: dict[str, int | str] = {"start": span.start, "end": span.end, "-end": -span.end, "position": position}
        if "label" in self.fields:
            values["label"] = normalize_entity_label(label)
        return tuple(values[name] for name in self.fields)

    def sorted(
        self, items: Iterable[_ItemT], *, span: Callable[[_ItemT], Span], label: Callable[[_ItemT], str] | None = None
    ) -> list[_ItemT]:
        """``items`` in this order; ``label`` is read only when the order names it."""
        indexed = list(enumerate(items))
        read = label or (lambda _item: "")
        indexed.sort(key=lambda pair: self.key(span(pair[1]), read(pair[1]), pair[0]))
        return [item for _, item in indexed]


BY_START = Order(("start", "position"))
"""Earlier start first; spans that start together keep input order."""
BY_START_END = Order(("start", "end", "position"))
"""Earlier, then shorter; identical spans keep input order."""
OUTER_FIRST = Order(("start", "-end", "position"))
"""Earlier, then longer; identical spans keep input order."""
CONTENT_ORDER = Order(("start", "end", "label", "position"))
"""Earlier, then shorter, then by label key: identical spans come out in one order whatever order they came in."""


def first_label(
    items: Iterable[_ItemT], *, span: Callable[[_ItemT], Span], label: Callable[[_ItemT], str]
) -> str | None:
    """The label of the first item with a non-empty label, by ``(start, end, label key, label)``, or ``None``: the
    same answer in any input order, and an identical span decided by its label key, then the label as given."""
    keyed = ((span(item), label(item)) for item in items)
    first = min(
        ((s.start, s.end, normalize_entity_label(text), text) for s, text in keyed if text),
        default=None,
    )
    return None if first is None else first[3]


def group_overlapping_spans(
    ordered_items: Iterable[_ItemT],
    *,
    span: Callable[[_ItemT], Span],
) -> list[tuple[_ItemT, ...]]:
    """Group start-ordered items into connected components of overlapping spans.

    Callers supply items sorted by span start and choose their own tie
    ordering. An item joins the current group when its span starts before
    the group's furthest end, so touching spans remain separate while nested
    and transitively overlapping spans stay together. On items sorted by
    ``BY_START_END`` the groups are exactly the groups of edits that conflict
    (neither ``precedes`` the other), insertions included.
    """
    groups: list[list[_ItemT]] = []
    reach = 0  # the current group's furthest end; unread until the first item starts a group
    for item in ordered_items:
        item_span = span(item)
        if groups and item_span.start < reach:
            groups[-1].append(item)
            reach = max(reach, item_span.end)
        else:
            groups.append([item])
            reach = item_span.end
    return [tuple(group) for group in groups]
