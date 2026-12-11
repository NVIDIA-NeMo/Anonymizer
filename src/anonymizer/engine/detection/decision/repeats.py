# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Repeat candidates: other occurrences of a candidate's exact spelling, for the decision model to judge.

A detector or the augmenter may find a value once while the same spelling occurs elsewhere in the record. Each
other whole-word occurrence becomes a candidate of its own, so it is kept or dropped in its own context ("May" the
name vs "may" the verb never match, and "May" the month vs "May" the name are judged separately). Nothing is
accepted here: a repeat is protected only if the decision model keeps it.

Occurrences are found with the same rule the detect step uses for an unspanned value (``MatchMode.EXACT``): the
value as spelled, whole words, so every occurrence that rule would count is judged here first.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterator

from anonymizer.engine.constants import REPEAT_DETECTION_RESULT_ID, SOURCE_KIND_REPEAT
from anonymizer.engine.schemas import AdmissionRoute, DetectionResult, DetectionResultBatch, Observation, SourceView
from anonymizer.engine.spans import Span
from anonymizer.engine.value_matching import MatchMode, matcher

logger = logging.getLogger("anonymizer.detection.decision")

MIN_REPEAT_VALUE_CHARS = 2
MAX_REPEATS_PER_VALUE = 200
REPEAT_SOURCE_INSTANCE = "exact_spelling"


def _occurrences(text: str, value: str) -> Iterator[Span]:
    """Every ``MatchMode.EXACT`` match of ``value`` in ``text``; none for a value that rule cannot judge."""
    for found in matcher(MatchMode.EXACT).match([value], text, "").values():
        yield from found.source


def build_repeat_detection_result(
    *, canonical_text: str, batch: DetectionResultBatch, source_view: SourceView
) -> DetectionResult:
    """One observation per uncovered occurrence of a candidate value, routed to the decision model.

    An occurrence is skipped when an existing candidate already covers it (same span, or a span containing it).
    A repeat takes its value's most common label (ties broken alphabetically); the decision model may relabel it.
    """
    existing = [observation.span for observation in batch.observations]
    labels_by_value: dict[str, Counter[str]] = {}
    for observation in batch.observations:
        value = observation.value
        if len(value.strip()) >= MIN_REPEAT_VALUE_CHARS and value == value.strip():
            labels_by_value.setdefault(value, Counter())[observation.label] += 1

    found: dict[Span, str] = {}
    for value in sorted(labels_by_value):
        counts = labels_by_value[value]
        label = min(counts, key=lambda item: (-counts[item], item))
        added = 0
        for span in _occurrences(canonical_text, value):
            if span in found or any(other.start <= span.start and span.end <= other.end for other in existing):
                continue
            if added == MAX_REPEATS_PER_VALUE:
                logger.warning(
                    "a candidate value repeats more than %d times; later occurrences are not judged",
                    MAX_REPEATS_PER_VALUE,
                )
                break
            found[span] = label
            added += 1

    observations = tuple(
        Observation(
            detection_result_id=REPEAT_DETECTION_RESULT_ID,
            observation_id=f"o{index}",
            source_text_ref=source_view.source_text_ref,
            value=canonical_text[span.slice],
            label=label,
            start_position=span.start,
            end_position=span.end,
            source_kind=SOURCE_KIND_REPEAT,
            source_instance=REPEAT_SOURCE_INSTANCE,
            admission_route=AdmissionRoute.llm_validation,
        )
        for index, (span, label) in enumerate(sorted(found.items(), key=lambda item: (item[0], item[1])), start=1)
    )
    return DetectionResult(
        detection_result_id=REPEAT_DETECTION_RESULT_ID,
        source_view=source_view,
        source_kind=SOURCE_KIND_REPEAT,
        source_instance=REPEAT_SOURCE_INSTANCE,
        observations=observations,
    )
