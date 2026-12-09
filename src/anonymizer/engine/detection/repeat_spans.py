# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The built-in detector's missed repeats: a span at each occurrence of a value it reported that no span covers.

Replace replaces spans only, so the built-in detector spans a repeat itself before it returns
(``builtin_detector_result``), as the union of the repeat and any span it straddles. The detect step then applies one
rule to every detector: in Replace, a reported value outside every kept span fails its row with ``unspanned_value``;
a custom detector gets no repeat spans, so its straddling repeat still fails the row.
"""

from __future__ import annotations

from anonymizer.engine.schemas import EntitiesSchema
from anonymizer.engine.schemas.detection import EntitySchema
from anonymizer.engine.spans import Span, Spans, relation
from anonymizer.engine.value_matching import MatchMode, count_values, entity_spans, matcher, normalized, plain_outside


def first_labels(returned: list[EntitySchema], pairs: list[tuple[str, list[str]]]) -> dict[str, str]:
    """Each reported value's label for an added span, by normalized key: the first returned span's (in detector
    order, before the collapse), else the value's first by-value label."""
    labels: dict[str, str] = {}
    for entity in returned:
        if entity.label:
            labels.setdefault(normalized(entity.value), entity.label)
    for value, listed in pairs:
        if listed:
            labels.setdefault(normalized(value), listed[0])
    return labels


_Part = tuple[int, int, str]


def _union_label(parts: list[_Part]) -> str:
    """The label of the longest part; between parts of equal length, the smaller label key."""
    return min(parts, key=lambda p: (p[0] - p[1], p[2]))[2]


def repeat_spans(text: str, kept: EntitiesSchema, values: list[str], labels: dict[str, str]) -> list[EntitySchema]:
    """A labelled span (``source="repeat"``) at each occurrence of a reported value outside every kept span.

    Occurrences are ``count_values``' undetected spans in ``MatchMode.EXACT`` (the reported spelling, so "may" gains
    no span from a reported ``May``), and for a value it cannot match (a one-character key in an unspaced script)
    each plain match outside the kept spans. An occurrence that contains, or lies inside, a kept or an earlier added
    span is added, and the collapse keeps the outer span. An occurrence that straddles one is added as their union:
    the cover of the occurrence and every span it straddles, widened until no kept or added span straddles the
    cover. The union takes the label of its longest original part (an occurrence or a kept span, never an earlier
    union; between parts of equal length, the smaller label key), so the same text gets the same label whichever
    part comes first. The collapse then drops the parts, and the detect step keeps their values in the by-value view.
    ``labels`` stay keyed by the folded ``normalized`` value (``first_labels``), so an exact repeat can take the label
    of a case or accent variant the detector returned first."""
    distinct = [v for v in dict.fromkeys(values) if v]
    spans = entity_spans(text, kept.entities)
    detected = Spans(span for span, _ in spans if span is not None)
    # Each taken span with the original parts it stands for: itself for a kept span or an occurrence, the parts it
    # absorbed for a union.
    taken: list[tuple[Span, list[_Part]]] = [
        (span, [(span.start, span.end, label)]) for span, label in spans if span is not None
    ]
    found: list[tuple[int, int, str]] = []
    for leftover in count_values(text, spans, "", distinct, mode=MatchMode.EXACT):
        found.extend((u.start, u.end, leftover.value) for u in leftover.undetected_spans)
    rule = matcher(MatchMode.EXACT)
    for value in distinct:
        if not rule.judges(value):
            found.extend((u.start, u.end, value) for u in plain_outside(value, text, detected))
    added: list[EntitySchema] = []
    for start, end, value in sorted(set(found)):
        label = labels.get(normalized(value))
        if not label:
            continue
        cover, parts = Span(start, end), [(start, end, label)]
        while hit := [t for t in taken if relation(cover, t[0]).straddling]:
            for span, absorbed in hit:
                parts.extend(absorbed)
                cover = Span(min(cover.start, span.start), max(cover.end, span.end))
        # The record is to be withheld when a union would cross JSON syntax, a field boundary or a region boundary.
        # The built-in detector spans one plain text column, which has none of these, so there is nothing to check.
        taken.append((cover, parts))
        added.append(
            EntitySchema(
                value=text[cover.start : cover.end],
                label=_union_label(parts),
                start_position=cover.start,
                end_position=cover.end,
                source="repeat",
            )
        )
    return added
