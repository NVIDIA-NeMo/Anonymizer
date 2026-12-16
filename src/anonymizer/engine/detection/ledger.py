# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One record's reported values as a ledger: an entry per value identity (``value_key``), holding the value's
spellings, its kept occurrences and the one label its repeat spans are written with.

The repeat step (``repeat_spans``) searches every spelling of an entry that ``spreads``, and its upper-case spellings
(``LedgerEntry.upper_spellings``), and labels each occurrence it adds with the entry's ``label``. The ledger is a
pure function of the record's kept spans and by-value pairs and does not depend on their order.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from operator import attrgetter
from typing import Literal

from anonymizer.engine.schemas.detection import EntitySchema
from anonymizer.engine.spans import Span, first_label
from anonymizer.folds import label_key, value_key

Decision = Literal["kept", "released"]

# The labels whose title-case spellings also spread to their all-upper-case copy (``LedgerEntry.upper_spellings``).
UPPER_COPY_LABELS = frozenset({"first_name", "last_name"})
# The fewest letters (``str.isalpha``) a spelling needs to gain an upper-case copy.
UPPER_COPY_MIN_LETTERS = 3


@dataclass(frozen=True)
class Occurrence:
    """One span of a value in the record, with absolute offsets in the record text.

    ``source`` is the span's ``EntitySchema.source``; ``"repeat"`` is reserved for spread copies, which are not
    written back into the ledger yet. ``score`` is a decision score, not the detector's confidence; nothing sets it
    yet, so it is ``None``.
    """

    span: Span
    spelling: str  # the span's value as detected
    label: str  # this occurrence's own label, "" kept as given
    source: str
    decision: Decision | None = None
    score: float | None = None


@dataclass(frozen=True)
class LedgerEntry:
    """One value identity of a record.

    ``spellings`` are the admitted spellings, kept ones in position order and then listed ones, each searched
    ``MatchMode.EXACT``. ``occurrences`` are the kept spans, in position order. ``labels`` are the distinct non-empty
    labels of those occurrences, in position order; a label only listed by value is not among them. ``label`` is
    the label written on the entry's repeat spans: the first kept occurrence's by position (``first_label``), else
    the first non-empty listed label, else ``None``. So ``label == labels[0]`` whenever ``labels`` is non-empty.
    """

    key: str  # folds.value_key
    spellings: tuple[str, ...]
    occurrences: tuple[Occurrence, ...]
    labels: tuple[str, ...]
    label: str | None

    @cached_property
    def upper_spellings(self) -> tuple[str, ...]:
        """The entry's second spellings: the all-upper-case copy (``str.upper``, no locale) of each spelling in title
        case (``str.istitle``) with at least ``UPPER_COPY_MIN_LETTERS`` letters, when the entry's ``label`` is
        ``first_name`` or ``last_name``; a copy that is already a spelling is left out. Letters are counted with
        ``str.isalpha``, so a combining mark, an apostrophe or a hyphen is not one. Forward only: an upper-case
        spelling gains no copy in another case, and a script without case has no title-case spelling, so it gains
        none."""
        if self.label is None or label_key(self.label) not in UPPER_COPY_LABELS:
            return ()
        copies = (
            s.upper() for s in self.spellings if s.istitle() and sum(c.isalpha() for c in s) >= UPPER_COPY_MIN_LETTERS
        )
        return tuple(dict.fromkeys(c for c in copies if c not in self.spellings))

    @cached_property
    def released(self) -> frozenset[Span]:
        """The spans of the entry's released occurrences, computed once per entry so ``spreads`` is a lookup."""
        return frozenset(o.span for o in self.occurrences if o.decision == "released")


def _position(o: Occurrence) -> tuple[int, int, str, str, str, str]:
    """Position order, with every field after the bounds breaking a tie, so the order of ``kept`` never shows."""
    return (o.span.start, o.span.end, label_key(o.label), o.label, o.source, o.spelling)


def build_ledger(kept: Sequence[EntitySchema], listed: Sequence[tuple[str, Sequence[str]]]) -> dict[str, LedgerEntry]:
    """The record's ledger, by ``value_key``: one entry per value of a kept span or a by-value pair.

    Pure and independent of the order of ``kept``: kept spans are taken by ``(start, end, label_key(label), label)``.
    A kept span whose offsets are not a range (negative, or ending before it starts) and an empty value are left
    out. A listed label is a fallback only: it is the entry's ``label`` when no kept occurrence has one.
    """
    occurrences: dict[str, list[Occurrence]] = {}
    for entity in kept:
        if entity.value and 0 <= entity.start_position <= entity.end_position:
            occurrence = Occurrence(
                span=Span(entity.start_position, entity.end_position),
                spelling=entity.value,
                label=entity.label,
                source=entity.source,
                decision="kept",
            )
            occurrences.setdefault(value_key(entity.value), []).append(occurrence)
    spellings: dict[str, dict[str, None]] = {}
    for key, found in occurrences.items():
        found.sort(key=_position)
        spellings[key] = dict.fromkeys(o.spelling for o in found)
    fallback: dict[str, str] = {}
    for value, labels in listed:
        if not value:
            continue
        key = value_key(value)
        spellings.setdefault(key, {}).setdefault(value)
        if key not in fallback and (named := next((label for label in labels if label), None)) is not None:
            fallback[key] = named
    ledger: dict[str, LedgerEntry] = {}
    for key, spelled in spellings.items():
        found = tuple(occurrences.get(key, ()))
        written = first_label(found, span=attrgetter("span"), label=attrgetter("label"))
        ledger[key] = LedgerEntry(
            key=key,
            spellings=tuple(spelled),
            occurrences=found,
            labels=tuple(dict.fromkeys(o.label for o in found if o.label)),
            label=written if written is not None else fallback.get(key),
        )
    return ledger


SpreadPolicy = Callable[[LedgerEntry, Span], bool]


def spreads(entry: LedgerEntry, at: Span) -> bool:
    """The default spread policy: an entry with a label gets a repeat span at the exact occurrence ``at``, unless
    one of its own occurrences at exactly ``at`` is released. Offsets are compared for equality, never containment,
    so a released range never exempts another span inside or around it. Nothing marks an occurrence released yet,
    so today this is the filter "the entry has a label"."""
    return entry.label is not None and at not in entry.released
