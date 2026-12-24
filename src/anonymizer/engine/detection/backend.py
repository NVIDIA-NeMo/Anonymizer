# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from typing import Any, SupportsFloat, SupportsIndex, SupportsInt

from anonymizer.config.entity_labels import normalize_entity_label
from anonymizer.engine.constants import (
    COL_AUGMENTATION_DETECTION_RESULT,
    COL_REGEX_DETECTION_RESULTS,
    COL_SEED_DETECTION_RESULT,
)
from anonymizer.engine.schemas import (
    AdmissionRoute,
    DetectionResult,
    DetectionResultBatch,
    Observation,
    SourceView,
)
from anonymizer.engine.spans import Span

logger = logging.getLogger(__name__)


def load_seed_detection_results(row: dict[str, Any]) -> DetectionResultBatch:
    """Load the initial detector's and the per-rule regex results, and the augmenter's once it has run: every
    observation the validator and admission see."""
    augmenter = row.get(COL_AUGMENTATION_DETECTION_RESULT)
    return DetectionResultBatch(
        results=(
            DetectionResult.model_validate(row[COL_SEED_DETECTION_RESULT]),
            *(DetectionResult.model_validate(result) for result in row.get(COL_REGEX_DETECTION_RESULTS, [])),
            *((DetectionResult.model_validate(augmenter),) if isinstance(augmenter, dict) else ()),
        )
    )


@dataclass(frozen=True)
class _GlinerDetectionBackend:
    """Translate the existing GLiNER response into source-bound observations."""

    source_instance: str
    source_kind: str = "initial_detector"

    def to_detection_result(
        self,
        *,
        detection_result_id: str,
        source_view: SourceView,
        canonical_text: str,
        raw_output: object,
        raw_indices: list[int] | None = None,
    ) -> DetectionResult:
        """Convert raw output to observations, rejecting source-text mismatches.

        When supplied, raw_indices receives the parsed reply index for each output observation.
        Whitespace is trimmed from source bounds before publishing each value.
        GLiNER derives text and offsets from the same span, so a text mismatch
        indicates inconsistent source text or offset mapping at the integration
        boundary. Fail the record rather than silently lose protection, and
        include only offsets in the error to avoid exposing source text.
        """
        if source_view.end_position > len(canonical_text):
            raise ValueError(
                f"source view end {source_view.end_position} exceeds canonical text length {len(canonical_text)}"
            )

        raw_entities = _extract_raw_entities(raw_output)
        candidates: list[tuple[Span, str, float | None, int]] = []
        for raw_index, raw_entity in enumerate(raw_entities):
            screened = screen_raw_entity(
                raw_entity,
                canonical_text,
                start_position=source_view.start_position,
                end_position=source_view.end_position,
            )
            if screened is not None:
                candidates.append((*screened, raw_index))

        sorted_candidates = sorted(
            candidates,
            key=lambda item: (
                item[0],
                normalize_entity_label(item[1]),
                item[2] is None,
                -(item[2] or 0.0),
                item[3],
            ),
        )
        if raw_indices is not None:
            raw_indices.extend(index for *_, index in sorted_candidates)
        observations = tuple(
            Observation(
                detection_result_id=detection_result_id,
                observation_id=f"o{observation_index}",
                source_text_ref=source_view.source_text_ref,
                value=canonical_text[span.slice],
                label=label,
                start_position=span.start,
                end_position=span.end,
                source_kind=self.source_kind,
                source_instance=self.source_instance,
                admission_route=AdmissionRoute.llm_validation,
                native_score=score,
            )
            for observation_index, (span, label, score, _) in enumerate(
                sorted_candidates,
                start=1,
            )
        )
        return DetectionResult(
            detection_result_id=detection_result_id,
            source_view=source_view,
            source_kind=self.source_kind,
            source_instance=self.source_instance,
            observations=observations,
        )


def screen_raw_entity(
    raw_entity: dict[str, Any] | dict[str, object],
    canonical_text: str,
    *,
    start_position: int = 0,
    end_position: int | None = None,
) -> tuple[Span, str, float | None] | None:
    """One raw detector item's eligibility: its trimmed source span, label and score, or ``None`` when it is skipped.

    Offsets are relative to ``canonical_text[start_position:end_position]`` (the whole text by default). An item
    with blank text, a blank label or unusable offsets is skipped. An item that ends past that text, or whose text
    does not match the source span, raises: the error names offsets only, never source text. Every step that ranks
    or folds raw items runs this first, so an item the backend would skip or reject never displaces a usable one.
    """
    end = len(canonical_text) if end_position is None else end_position
    view_length = end - start_position
    raw_text = raw_entity.get("text")
    raw_label = raw_entity.get("label")
    detector_text = raw_text.strip() if isinstance(raw_text, str) else ""
    label = raw_label.strip() if isinstance(raw_label, str) else ""
    view_relative_start = _coerce_int(raw_entity.get("start"))
    view_relative_end = _coerce_int(raw_entity.get("end"))
    score = _coerce_finite_float(raw_entity.get("score"))
    if not detector_text or not label:
        return None
    if (
        view_relative_start is None
        or view_relative_end is None
        or view_relative_start < 0
        or view_relative_end <= view_relative_start
    ):
        return None
    if view_relative_end > view_length:
        raise ValueError(
            f"Detector entity span [{view_relative_start}, {view_relative_end}) "
            f"ends past the source text of length {view_length}"
        )
    span = Span(view_relative_start, view_relative_end).shifted(start_position)
    source_value = canonical_text[span.slice]
    if detector_text.casefold() != source_value.strip().casefold():
        raise ValueError(f"Detector entity text does not match the source span at offsets [{span.start}, {span.end})")
    leading = len(source_value) - len(source_value.lstrip())
    trailing = len(source_value) - len(source_value.rstrip())
    return Span(span.start + leading, span.end - trailing), label, score


DetectorKey = tuple[int, int, str]


@dataclass(frozen=True, slots=True)
class RankedReport:
    key: DetectorKey
    score: float
    entity: dict[str, Any]


def rank_raw_entity(entity: dict[str, Any], text: str) -> RankedReport | None:
    """Use the backend's trimmed offsets and finite score when folding reports across reads or detectors.

    Keep the original report for downstream parsing. A missing score ranks below every finite score.
    """
    screened = screen_raw_entity(entity, text)
    if screened is None:
        return None
    span, label, score = screened
    key = span.start, span.end, normalize_entity_label(label)
    return RankedReport(key, score if score is not None else float("-inf"), entity)


def _extract_raw_entities(raw_output: object) -> list[dict[str, object]]:
    if isinstance(raw_output, str):
        try:
            payload = json.loads(raw_output)
        except json.JSONDecodeError as exc:
            logger.warning(
                "Failed to parse GLiNER JSON output (error=%s, length=%d)",
                exc.msg,
                len(raw_output),
            )
            return []
    elif isinstance(raw_output, dict):
        payload = raw_output
    else:
        return []
    if not isinstance(payload, dict):
        return []
    raw_entities = payload.get("entities", [])
    if not isinstance(raw_entities, list):
        return []
    return [item for item in raw_entities if isinstance(item, dict)]


def _coerce_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if not isinstance(value, (str, bytes, bytearray, SupportsInt, SupportsIndex)):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _coerce_finite_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (str, bytes, bytearray, SupportsFloat, SupportsIndex)):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None
