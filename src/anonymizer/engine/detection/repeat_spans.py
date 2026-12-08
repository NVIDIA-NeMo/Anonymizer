# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The built-in detector's missed repeats: a span at each occurrence of a value it reported that no span covers.

Replace replaces spans only, so the built-in detector spans a repeat itself before it returns
(``builtin_detector_result``). The detect step then applies one rule to every detector: in Replace, a reported value
outside every kept span fails its row with ``unspanned_value``.
"""

from __future__ import annotations

from anonymizer.engine.schemas import EntitiesSchema
from anonymizer.engine.schemas.detection import EntitySchema
from anonymizer.engine.spans import Spans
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


def repeat_spans(text: str, kept: EntitiesSchema, values: list[str], labels: dict[str, str]) -> list[EntitySchema]:
    """A labelled span (``source="repeat"``) at each occurrence of a reported value outside every kept span.

    Occurrences are ``count_values``' undetected spans in ``MatchMode.EXACT`` (the reported spelling, so "may" gains
    no span from a reported ``May``), and for a value it cannot match (a one-character key in an unspaced script)
    each plain match outside the kept spans. An occurrence that partly overlaps a kept or an earlier added span is
    left out, so the row still fails ``unspanned_value``; one that contains, or lies inside, a kept or an earlier
    added span is added, and the collapse keeps the outer span. ``labels`` stay keyed by the folded ``normalized`` value (``first_labels``), so an
    exact repeat can take the label of a case or accent variant the detector returned first."""
    distinct = [v for v in dict.fromkeys(values) if v]
    spans = entity_spans(text, kept.entities)
    detected = Spans(span for span, _ in spans if span is not None)
    taken = [(span.start, span.end) for span in detected]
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
        crosses = any(
            s < end and start < e and not (start <= s and e <= end) and not (s <= start and end <= e) for s, e in taken
        )
        if label and not crosses:
            taken.append((start, end))
            added.append(
                EntitySchema(
                    value=text[start:end], label=label, start_position=start, end_position=end, source="repeat"
                )
            )
    return added
