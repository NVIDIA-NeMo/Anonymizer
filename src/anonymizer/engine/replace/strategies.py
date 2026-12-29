# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from anonymizer.config.replace_strategies import LocalReplaceMethod
from anonymizer.engine.constants import (
    COL_FINAL_ENTITIES,
    COL_TEXT,
)
from anonymizer.engine.detection.postprocess import EntitySpan
from anonymizer.engine.edits import Edit, Edits, Prefer
from anonymizer.engine.schemas import EntitiesSchema, EntityReplacementMapSchema
from anonymizer.engine.spans import OUTER_FIRST, Span

logger = logging.getLogger("anonymizer")


@dataclass(frozen=True)
class ReplacementEntry:
    original: str
    label: str
    synthetic: str


@dataclass(frozen=True)
class ReplacementApplication:
    """Sanitized facts about an offset replacement attempt."""

    targeted_span_count: int
    applied_span_count: int
    skipped_span_count: int
    skipped_span_label_counts: dict[str, int]

    def to_metrics(self) -> dict[str, int | str]:
        # Label counts are JSON text: an empty dict infers as a childless Arrow struct,
        # which Parquet cannot write, and dict cells infer differently per batch.
        return {
            "targeted_span_count": self.targeted_span_count,
            "applied_span_count": self.applied_span_count,
            "skipped_span_count": self.skipped_span_count,
            "skipped_span_label_counts": json.dumps(self.skipped_span_label_counts, sort_keys=True),
        }


def apply_local_replace_strategy(
    dataframe: pd.DataFrame,
    *,
    strategy: LocalReplaceMethod,
    text_column: str = COL_TEXT,
    entities_column: str = COL_FINAL_ENTITIES,
) -> pd.DataFrame:
    """Apply deterministic local replace strategy on detected entities (runs on the graph kernel)."""
    from anonymizer.engine.replace.route import run_local_route

    return run_local_route(dataframe, strategy=strategy, text_column=text_column, entities_column=entities_column)


def _build_local_replacement_map(
    entities: EntitiesSchema, strategy: LocalReplaceMethod
) -> dict[str, list[dict[str, str]]]:
    if not entities.entities:
        return {"replacements": []}
    replacements: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for entity in entities.entities:
        if not entity.value or not entity.label:
            continue
        key = (entity.value, entity.label)
        if key in seen:
            continue
        seen.add(key)
        synthetic = strategy.replace(text=entity.value, label=entity.label)
        replacements.append({"original": entity.value, "label": entity.label, "synthetic": synthetic})
    return {"replacements": replacements}


def apply_replacements_to_spans(
    text: str,
    entities: EntitiesSchema,
    replacements: list[ReplacementEntry],
    *,
    allow_value_fallback: bool,
) -> tuple[str, ReplacementApplication]:
    """Apply replacements once per admitted source span, without cascade matching.

    Every admitted span must be in range, non-overlapping, and exactly match the
    entity value.  Tuple matches are label-aware.  The legacy value-only fallback
    is available only when the value has one unambiguous synthetic value.
    """
    spans = tuple(
        (entity.start_position, entity.end_position, entity.value, entity.label) for entity in entities.entities
    )
    return _apply_span_entries(text, spans, replacements, allow_value_fallback=allow_value_fallback)


def apply_entity_spans(
    text: str,
    entities: tuple[EntitySpan, ...],
    replacements: list[ReplacementEntry],
    *,
    allow_value_fallback: bool,
) -> tuple[str, ReplacementApplication]:
    """Apply immutable graph detections through the canonical replacement algorithm."""
    spans = tuple((e.start_position, e.end_position, e.value, e.label) for e in entities)
    return _apply_span_entries(text, spans, replacements, allow_value_fallback=allow_value_fallback)


def _apply_span_entries(
    text: str,
    spans: tuple[tuple[int, int, str, str], ...],
    replacements: list[ReplacementEntry],
    *,
    allow_value_fallback: bool,
) -> tuple[str, ReplacementApplication]:
    if not spans:
        return text, ReplacementApplication(0, 0, 0, {})
    edits, skipped = replacement_edits(text, spans, replacements, allow_value_fallback=allow_value_fallback)
    return edits.apply(), ReplacementApplication(
        targeted_span_count=len(spans),
        applied_span_count=len(edits),
        skipped_span_count=sum(skipped.values()),
        skipped_span_label_counts=dict(sorted(skipped.items())),
    )


def replacement_edits(
    text: str,
    spans: tuple[tuple[int, int, str, str], ...],
    replacements: list[ReplacementEntry],
    *,
    allow_value_fallback: bool,
) -> tuple[Edits, Counter[str]]:
    """The edits replacement applies to ``text``, and the spans it skips counted per label.

    Each ``(start, end, value, label)`` span that is a non-empty range of ``text`` holding its value, and has a
    substitute, becomes an edit; among edits that overlap, the one that starts first stands, and at one start the
    longer (``Prefer(OUTER_FIRST)``; identical spans keep input order). So of nested spans the outer one stands, as
    the detect step's ``covered_spans`` keeps it. Every span that does not stand is counted as skipped under its
    label."""
    by_value_label, by_value = _index_replacements(replacements)
    skipped: Counter[str] = Counter()
    candidates: list[Edit] = []
    for start, end, value, label in spans:
        span = Span.in_text(start, end, text)
        synthetic = (
            None
            if span is None or text[span.slice] != value
            else _resolve_synthetic(
                value,
                label,
                by_value_label=by_value_label,
                by_value=by_value,
                allow_value_fallback=allow_value_fallback,
            )
        )
        if span is None or synthetic is None:
            skipped[label or "unknown"] += 1
        else:
            candidates.append(Edit(span, synthetic, label))
    edits, rejected = Edits.admit(text, candidates, Prefer(OUTER_FIRST))
    skipped.update(r.edit.label or "unknown" for r in rejected)
    return edits, skipped


def _index_replacements(
    replacements: list[ReplacementEntry],
) -> tuple[dict[tuple[str, str], set[str]], dict[str, set[str]]]:
    by_value_label: dict[tuple[str, str], set[str]] = {}
    by_value: dict[str, set[str]] = {}
    for replacement in replacements:
        by_value_label.setdefault((replacement.original, replacement.label), set()).add(replacement.synthetic)
        by_value.setdefault(replacement.original, set()).add(replacement.synthetic)
    return by_value_label, by_value


def _resolve_synthetic(
    value: str,
    label: str,
    *,
    by_value_label: dict[tuple[str, str], set[str]],
    by_value: dict[str, set[str]],
    allow_value_fallback: bool,
) -> str | None:
    tuple_synthetics = by_value_label.get((value, label), set())
    if len(tuple_synthetics) == 1:
        return next(iter(tuple_synthetics))
    value_synthetics = by_value.get(value, set())
    if allow_value_fallback and len(value_synthetics) == 1:
        return next(iter(value_synthetics))
    return None


def exact_edits(
    source: str, entities: Sequence[tuple[Span | None, str]], replacements: Sequence[ReplacementEntry]
) -> Edits:
    """Reconstruct the verification edits by exact source spelling and label, without value fallback."""
    patches = {(r.original, r.label): r.synthetic for r in replacements}
    return Edits(
        source,
        (
            Edit(span, patch, label)
            for span, label in entities
            if span is not None and (patch := patches.get((source[span.slice], label))) is not None
        ),
    )


def _parse_replacements(raw: str | dict | object) -> list[ReplacementEntry]:
    """Parse raw replacement map (JSON string or dict) into typed entries."""
    return [
        ReplacementEntry(original=e.original, label=e.label, synthetic=e.synthetic)
        for e in EntityReplacementMapSchema.from_raw(raw, on_invalid="skip")
    ]
