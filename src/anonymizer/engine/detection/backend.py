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
    COL_REPEAT_DETECTION_RESULT,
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
    """Load the initial detector and independent per-rule regex results."""
    return DetectionResultBatch(
        results=(
            DetectionResult.model_validate(row[COL_SEED_DETECTION_RESULT]),
            *(DetectionResult.model_validate(result) for result in row.get(COL_REGEX_DETECTION_RESULTS, [])),
        )
    )


def load_candidate_detection_results(row: dict[str, Any], *, include_repeats: bool = True) -> DetectionResultBatch:
    """Load every candidate source: the detector, regex rules, the augmenter and (when built) repeat occurrences."""
    results = [*load_seed_detection_results(row).results]
    if row.get(COL_AUGMENTATION_DETECTION_RESULT) is not None:
        results.append(DetectionResult.model_validate(row[COL_AUGMENTATION_DETECTION_RESULT]))
    if include_repeats and row.get(COL_REPEAT_DETECTION_RESULT) is not None:
        results.append(DetectionResult.model_validate(row[COL_REPEAT_DETECTION_RESULT]))
    return DetectionResultBatch(results=tuple(results))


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
    ) -> DetectionResult:
        """Convert raw output to observations, rejecting source-text mismatches.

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

        view_text = canonical_text[source_view.span.slice]
        raw_entities = _extract_raw_entities(raw_output)
        candidates: list[tuple[Span, str, float | None, int]] = []
        for raw_index, raw_entity in enumerate(raw_entities):
            raw_text = raw_entity.get("text")
            raw_label = raw_entity.get("label")
            detector_text = raw_text.strip() if isinstance(raw_text, str) else ""
            label = raw_label.strip() if isinstance(raw_label, str) else ""
            view_relative_start = _coerce_int(raw_entity.get("start"))
            view_relative_end = _coerce_int(raw_entity.get("end"))
            score = _coerce_finite_float(raw_entity.get("score"))
            if not detector_text or not label:
                continue
            if (
                view_relative_start is None
                or view_relative_end is None
                or view_relative_start < 0
                or view_relative_end <= view_relative_start
            ):
                continue
            if view_relative_end > len(view_text):
                raise ValueError(
                    f"Detector entity span [{view_relative_start}, {view_relative_end}) "
                    f"ends past the source text of length {len(view_text)}"
                )
            span = Span(view_relative_start, view_relative_end).shifted(source_view.start_position)
            source_value = canonical_text[span.slice]
            if detector_text.casefold() != source_value.strip().casefold():
                raise ValueError(
                    f"Detector entity text does not match the source span at offsets [{span.start}, {span.end})"
                )
            leading = len(source_value) - len(source_value.lstrip())
            trailing = len(source_value) - len(source_value.rstrip())
            candidates.append((Span(span.start + leading, span.end - trailing), label, score, raw_index))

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
