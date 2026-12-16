# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The built-in detector's missed repeats: a span at each occurrence of a value it reported that no span covers.

Replace replaces spans only, so the built-in detector spans a repeat itself before it returns
(``builtin_detector_result``), as the union of the repeat and any span it straddles. The detect step then applies one
rule to every detector: in Replace, a reported value outside every kept span fails its row with ``unspanned_value``;
a custom detector gets no repeat spans, so its straddling repeat still fails the row.
"""

from __future__ import annotations

from bisect import insort
from collections.abc import Mapping
from dataclasses import dataclass
from operator import attrgetter

from anonymizer.engine.detection.ledger import LedgerEntry, SpreadPolicy, spreads
from anonymizer.engine.schemas import EntitiesSchema
from anonymizer.engine.schemas.detection import EntitySchema
from anonymizer.engine.spans import Span, Spans, relation, straddlers
from anonymizer.engine.value_matching import MatchMode, entity_spans, exact_spans, matcher, plain_outside

_Part = tuple[int, int, str]
_BY_START = attrgetter("start", "end")
_BY_END = attrgetter("end", "start")


def _union_label(parts: list[_Part]) -> str:
    """The label of the longest part; between parts of equal length, the smaller label key."""
    return min(parts, key=lambda p: (p[0] - p[1], p[2]))[2]


def _cover_labels(originals: list[_Part]) -> dict[tuple[int, int], str]:
    """The label of each union, by its extent: the originals (kept spans and occurrences) are grouped into connected
    sets by straddle, and each set of more than one takes the label of its longest member over its cover; sets with
    the same cover, and an original whose extent is such a cover, share one label.
    Independent of the order the occurrences are processed in."""
    parent = list(range(len(originals)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # Sweep in start order: only a span starting before ``a`` ends can straddle it.
    order = sorted(range(len(originals)), key=lambda k: originals[k][0])
    for n, i in enumerate(order):
        a_start, a_end, _ = originals[i]
        for m in range(n + 1, len(order)):
            j = order[m]
            b_start, b_end, _ = originals[j]
            if b_start >= a_end:
                break
            if relation(Span(a_start, a_end), Span(b_start, b_end)).straddling:
                parent[root(i)] = root(j)
    groups: dict[int, list[_Part]] = {}
    for i, part in enumerate(originals):
        groups.setdefault(root(i), []).append(part)
    members: dict[tuple[int, int], list[_Part]] = {}
    for group in groups.values():
        if len(group) > 1:
            members.setdefault((min(p[0] for p in group), max(p[1] for p in group)), []).extend(group)
    for group in groups.values():
        if len(group) == 1 and (group[0][0], group[0][1]) in members:
            members[(group[0][0], group[0][1])].extend(group)
    return {extent: _union_label(group) for extent, group in members.items()}


@dataclass(frozen=True)
class Spread:
    """What the repeat step adds for one record: the spans (``repeat_spans``) and, of the occurrences behind them,
    those found through an entry's upper-case spelling (``LedgerEntry.upper_spellings``), in position order. A case
    copy's span is ``added``'s span at that extent, or the union that covers it."""

    added: list[EntitySchema]
    case_copies: tuple[Span, ...] = ()


def repeat_spans(
    text: str, kept: EntitiesSchema, ledger: Mapping[str, LedgerEntry], policy: SpreadPolicy = spreads
) -> list[EntitySchema]:
    """The spans ``spread`` adds, with no case copy (no ``copies_at``)."""
    return spread(text, kept, ledger, policy).added


def spread(
    text: str,
    kept: EntitiesSchema,
    ledger: Mapping[str, LedgerEntry],
    policy: SpreadPolicy = spreads,
    copies_at: frozenset[Span] = frozenset(),
) -> Spread:
    """A labelled span (``source="repeat"``) at each occurrence of a ledger spelling outside every kept span.

    Every spelling of every ledger entry, and every upper-case spelling (``LedgerEntry.upper_spellings``) that is not
    already some entry's spelling, is searched in ``MatchMode.EXACT`` (``exact_spans``: the spelling as given,
    so "may" gains no span from a reported ``May``), and a spelling the matcher cannot judge (a one-character key in
    an unspaced script) by each plain match outside the kept spans. An occurrence is added when ``policy`` allows it
    for its entry, labelled with the entry's ``label``: spellings with one ``value_key`` (case and whitespace
    variants) share that label, and a spelling that differs otherwise (an accent, a normalization form) has its own; an
    upper-case spelling takes its entry's label and is added only at an extent in ``copies_at`` (the extents a
    detector proposed and the validator dropped), so with none given no case copy is added.
    An occurrence that contains, or lies inside, a kept or an earlier added span is added, and the collapse keeps the
    outer span. An occurrence that straddles one is added as their union: the cover of the occurrence and every span
    it straddles, widened until no kept or added span straddles the cover. The union takes the label of its longest
    original part (an occurrence or a kept span, never an earlier union; between parts of equal length, the smaller
    label key), counted over the whole connected set of parts and shared by every union with the same cover
    (``_cover_labels``), so the same text gets the same label whichever part comes first. The collapse then drops the
    parts, and the detect step keeps their values in the by-value view."""
    spans = entity_spans(text, kept.entities)
    detected = Spans(span for span, _ in spans if span is not None)
    kept_parts: list[_Part] = [(span.start, span.end, label) for span, label in spans if span is not None]
    rule = matcher(MatchMode.EXACT)
    # Each spelling, and its match key, names its entry: an entry's own spellings first, then the upper-case
    # spellings no entry already holds. An upper-case spelling can have another ``value_key`` than its entry ("IŞIK"
    # for "Işık"), so the entry is looked up here, not by key.
    owner: dict[str, LedgerEntry] = {}
    for entry in ledger.values():
        for spelling in entry.spellings:
            if spelling:
                owner.setdefault(spelling, entry)
                owner.setdefault(rule.key(spelling), entry)
    spellings = list(dict.fromkeys(s for entry in ledger.values() for s in entry.spellings if s))
    upper: set[str] = set()
    for entry in ledger.values():
        for spelling in entry.upper_spellings:
            if spelling not in owner and rule.key(spelling) not in owner:
                owner[spelling] = owner[rule.key(spelling)] = entry
                upper.update((spelling, rule.key(spelling)))
                spellings.append(spelling)
    found: set[tuple[int, int, str]] = set()
    for key, matches in exact_spans(text, spellings).items():
        found.update((u.start, u.end, key) for u in detected.uncovered(matches))
    for spelling in spellings:
        if not rule.judges(spelling):
            found.update((u.start, u.end, spelling) for u in plain_outside(spelling, text, detected))
    occurrences: list[_Part] = []
    case_copies: list[Span] = []
    for start, end, spelling in sorted(found):
        entry = owner[spelling]
        if spelling in upper and Span(start, end) not in copies_at:
            continue
        if policy(entry, Span(start, end)) and entry.label:
            occurrences.append((start, end, entry.label))
            if spelling in upper:
                case_copies.append(Span(start, end))
    if not occurrences:
        return Spread([])
    cover_labels = _cover_labels(kept_parts + occurrences)
    # The kept spans, and the added spans in two sorted lists; a union's label comes from ``cover_labels``, so only
    # its extent is kept.
    kept_spans = Spans(Span(s, e) for s, e, _ in kept_parts)
    added_by_start: list[Span] = []
    added_by_end: list[Span] = []
    added: list[EntitySchema] = []
    for start, end, label in occurrences:
        cover = Span(start, end)
        while hit := kept_spans.crossing(cover) + straddlers(added_by_start, added_by_end, cover):
            cover = Span(min(cover.start, *(t.start for t in hit)), max(cover.end, *(t.end for t in hit)))
        # The record is to be withheld when a union would cross JSON syntax, a field boundary or a region boundary.
        # The built-in detector spans one plain text column, which has none of these, so there is nothing to check.
        insort(added_by_start, cover, key=_BY_START)
        insort(added_by_end, cover, key=_BY_END)
        # A union formed part-way (inside a larger one, which the collapse keeps) is emitted as the occurrence alone,
        # so every emitted union is a whole connected set and carries its set's label.
        if (cover.start, cover.end) not in cover_labels:
            cover = Span(start, end)
        added.append(
            EntitySchema(
                value=text[cover.start : cover.end],
                label=cover_labels.get((cover.start, cover.end), label),
                start_position=cover.start,
                end_position=cover.end,
                source="repeat",
            )
        )
    return Spread(added, tuple(case_copies))
