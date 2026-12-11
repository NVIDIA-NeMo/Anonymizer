# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the custom column generator pipeline steps.

These test the *composed* behavior: raw inputs flowing through
detect + augment → decide → admit → reconcile → finalize, with the same kinds of
tricky strings and edge cases that real detector output produces.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from anonymizer.config.decision import DecisionProfile
from anonymizer.engine.constants import (
    COL_ADMISSION_RESULTS,
    COL_ADMITTED_CANDIDATES,
    COL_DETECTED_ENTITIES,
    COL_INITIAL_TAGGED_TEXT,
    COL_MERGED_ENTITIES,
    COL_RAW_DETECTED,
    COL_RECONCILED_CANDIDATES,
    COL_REGEX_DETECTION_RESULTS,
    COL_SEED_DETECTION_RESULT,
    COL_SEED_ENTITIES,
    COL_SEED_ENTITIES_JSON,
    COL_SEED_VALIDATION_CANDIDATES,
    COL_TAG_NOTATION,
    COL_TAGGED_TEXT,
    COL_TEXT,
    COL_VALIDATION_CANDIDATES,
    COL_VALIDATION_DECISIONS,
    COL_VALIDATION_INVENTORIES,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.augmentation import augment_row_async
from anonymizer.engine.detection.custom_columns import (
    _parse_entity_spans,
    admit_validation_decisions,
    apply_validation_to_seed_entities,
    finalize_entities,
    merge_and_build_candidates,
    parse_detected_entities,
    prepare_validation_inputs,
)
from anonymizer.engine.detection.decision.validation import DecisionValidationParams, decision_validate_row_async
from anonymizer.engine.schemas import (
    AdmissionResults,
    AdmissionRoute,
    AdmissionStatus,
    AugmentedEntitiesSchema,
    DetectionResult,
    Observation,
    SourceTextRef,
    SourceView,
)
from anonymizer.engine.workflow_columns.detection.config import DetectionTransformConfig, DetectionTransformOperation
from anonymizer.engine.workflow_columns.detection.impl import DetectionTransformGenerator

_MENU = ["first_name", "last_name", "full_name", "city", "country"]


def test_parse_entity_spans_handles_malformed_payload() -> None:
    assert _parse_entity_spans([]) == []


def test_parse_entity_spans_defaults_missing_keys() -> None:
    """After a parquet round-trip some keys may be absent."""
    spans = _parse_entity_spans({"entities": [{"value": "Bob", "label": "first_name"}]})
    assert spans[0].entity_id == ""
    assert spans[0].start_position == 0
    assert spans[0].score == 0.0
    assert spans[0].source == "detector"


def _raw(entities: list[dict[str, Any]]) -> str:
    return json.dumps({"entities": entities})


class _FakeDecider:
    """Answers by marked span: P(keep) per value, and a label distribution per value (default: the proposed label)."""

    def __init__(self, keep: dict[str, float], labels: dict[str, dict[str, float]] | None = None) -> None:
        self.keep = keep
        self.labels = labels or {}

    async def decide(self, http: httpx.AsyncClient, *, state: dict[str, Any], questions: dict[str, Any]) -> dict:
        value = state["marked_span"]
        answers: dict[str, Any] = {"keep": {"type": "noul", "noul": self.keep.get(value, 0.9)}}
        if "label" in questions:
            answers["label"] = {"probabilities": self.labels.get(value, {state["detector_label"]: 1.0})}
        return answers


def _seed_row(text: str, value: str | None = None, label: str = "first_name") -> dict[str, Any]:
    """A row whose detector found ``value`` (default: the whole text) once, routed to the decision model."""
    value = text if value is None else value
    source_ref = SourceTextRef(record_id="record-1", field_id=COL_TEXT)
    start = text.index(value)
    observation = Observation(
        detection_result_id="r1",
        observation_id="o1",
        source_text_ref=source_ref,
        value=value,
        label=label,
        start_position=start,
        end_position=start + len(value),
        source_kind="initial_detector",
        source_instance="gliner-pii-detector",
        admission_route=AdmissionRoute.llm_validation,
        native_score=0.9,
    )
    detection_result = DetectionResult(
        detection_result_id="r1",
        source_view=SourceView(source_text_ref=source_ref, start_position=0, end_position=len(text)),
        source_kind=observation.source_kind,
        source_instance=observation.source_instance,
        observations=(observation,),
    )
    return {
        RECORD_ID_COLUMN: "record-1",
        COL_TEXT: text,
        COL_SEED_DETECTION_RESULT: detection_result.model_dump(mode="json"),
        COL_REGEX_DETECTION_RESULTS: [],
    }


def _augment(row: dict[str, Any], entities: list[dict[str, str]]) -> None:
    facade = Mock()
    facade.agenerate = AsyncMock(return_value=(AugmentedEntitiesSchema.model_validate({"entities": entities}), []))
    asyncio.run(
        augment_row_async(
            row=row,
            prompt_template="Source: {{ __nemo_anonymizer_text_input__ }}",
            model_alias="augmenter-model",
            facade=facade,
        )
    )


def _decide(
    row: dict[str, Any],
    decider: _FakeDecider | None = None,
    *,
    allowed: list[str] | None = None,
    excluded: list[str] | None = None,
) -> None:
    params = DecisionValidationParams(
        profile=DecisionProfile(),
        labels=_MENU,
        allowed_entity_labels=allowed,
        excluded_entity_labels=excluded or [],
    )
    asyncio.run(decision_validate_row_async(row, params, decider or _FakeDecider(keep={})))  # ty: ignore[invalid-argument-type]


def _admitted_row(
    text: str,
    value: str | None = None,
    label: str = "first_name",
    *,
    augmented: list[dict[str, str]] | None = None,
    decider: _FakeDecider | None = None,
    allowed: list[str] | None = None,
    excluded: list[str] | None = None,
) -> dict[str, Any]:
    row = _seed_row(text, value, label)
    _augment(row, augmented or [])
    _decide(row, decider, allowed=allowed, excluded=excluded)
    admit_validation_decisions(row, allowed_entity_labels=allowed, excluded_entity_labels=excluded)
    apply_validation_to_seed_entities(row)
    return row


def test_parse_produces_seed_entities_and_notation() -> None:
    text = "Call (555) 123-4567 today"
    raw = _raw(
        [
            {
                "text": "(555) 123-4567",
                "label": "phone_number",
                "start": 5,
                "end": 19,
                "score": 0.95,
            },
        ]
    )
    row: dict[str, Any] = {
        RECORD_ID_COLUMN: "record-1",
        COL_TEXT: text,
        COL_RAW_DETECTED: raw,
    }
    result = parse_detected_entities(row, detection_result_id="r1", source_instance="gliner")
    assert len(result[COL_SEED_ENTITIES]["entities"]) == 1
    assert result[COL_SEED_ENTITIES]["entities"][0]["value"] == "(555) 123-4567"
    detection_result = DetectionResult.model_validate(result[COL_SEED_DETECTION_RESULT])
    assert detection_result.detection_result_id == "r1"
    assert detection_result.observations[0].observation_id == "o1"
    assert detection_result.source_view.source_text_ref.record_id == "record-1"
    assert result[COL_TAG_NOTATION] in {"xml", "bracket", "paren", "sentinel"}


def test_prepare_validation_inputs_keeps_overlapping_candidates_without_rendering_text() -> None:
    row: dict[str, Any] = {
        COL_TEXT: "John Doe arrived",
        COL_SEED_ENTITIES: {
            "entities": [
                {"id": "a", "value": "John Doe", "label": "full_name", "start_position": 0, "end_position": 8},
                {"id": "b", "value": "John", "label": "first_name", "start_position": 0, "end_position": 4},
            ]
        },
    }
    input_columns = set(row)
    result = prepare_validation_inputs(row)
    assert set(result) - input_columns == {COL_SEED_VALIDATION_CANDIDATES}
    assert [(item["value"], item["label"]) for item in result[COL_SEED_VALIDATION_CANDIDATES]["candidates"]] == [
        ("John Doe", "full_name"),
        ("John", "first_name"),
    ]
    config = DetectionTransformConfig(
        name=COL_SEED_VALIDATION_CANDIDATES,
        operation=DetectionTransformOperation.PREPARE_VALIDATION_INPUTS,
    )
    assert config.side_effect_columns == []
    assert getattr(prepare_validation_inputs, "custom_column_metadata").get("side_effect_columns", []) == []


def test_merge_and_build_candidates_writes_schema_shaped_payloads() -> None:
    row = _admitted_row("Alice works at Acme in Seattle.", "Alice")

    input_columns = set(row)
    result = merge_and_build_candidates(row)
    assert set(result) - input_columns == {COL_MERGED_ENTITIES, COL_RECONCILED_CANDIDATES, COL_VALIDATION_CANDIDATES}
    assert "entities" in result[COL_MERGED_ENTITIES]
    assert isinstance(result[COL_MERGED_ENTITIES]["entities"], list)
    assert "candidates" in result[COL_VALIDATION_CANDIDATES]
    assert isinstance(result[COL_VALIDATION_CANDIDATES]["candidates"], list)


def test_merge_preserves_admission_exclusion_before_overlap_resolution() -> None:
    row = _admitted_row(
        "Alice Johnson",
        "Alice",
        augmented=[{"value": "Alice Johnson", "context_after": "", "label": " Full_Name "}],
        excluded=["full_name"],
    )
    result = merge_and_build_candidates(row)

    merged = result[COL_MERGED_ENTITIES]["entities"]
    assert [(entity["value"], entity["label"]) for entity in merged] == [("Alice", "first_name")]


def test_reclassification_to_excluded_label_is_filtered_at_admission() -> None:
    row = _admitted_row(
        "San Diego",
        label="country",
        decider=_FakeDecider(keep={}, labels={"San Diego": {"country": 0.1, "city": 0.9}}),
        excluded=[" CITY "],
    )

    assert row[COL_ADMITTED_CANDIDATES] == {"candidates": []}
    assert json.loads(row[COL_SEED_ENTITIES_JSON]) == []
    assert row[COL_INITIAL_TAGGED_TEXT] == "San Diego"


def test_merge_does_not_restore_excluded_seed_entities() -> None:
    row = _admitted_row("San Diego", label=" City ", excluded=["city"])
    result = merge_and_build_candidates(row)

    assert result[COL_MERGED_ENTITIES]["entities"] == []
    assert result[COL_VALIDATION_CANDIDATES]["candidates"] == []


def test_finalize_preserves_admission_exclusion_after_reclassification() -> None:
    row = _admitted_row(
        "San Diego",
        label="country",
        decider=_FakeDecider(keep={}, labels={"San Diego": {"country": 0.1, "city": 0.9}}),
        excluded=["city"],
    )
    merge_and_build_candidates(row)

    result = finalize_entities(row)

    assert result[COL_DETECTED_ENTITIES]["entities"] == []
    assert result[COL_TAGGED_TEXT] == "San Diego"


def test_finalize_preserves_admission_label_scope_after_reclassification() -> None:
    row = _admitted_row(
        "San Diego",
        label="country",
        decider=_FakeDecider(keep={}, labels={"San Diego": {"country": 0.1, "city": 0.9}}),
        allowed=["country"],
    )
    merge_and_build_candidates(row)

    result = finalize_entities(row)

    assert result[COL_DETECTED_ENTITIES]["entities"] == []
    assert result[COL_TAGGED_TEXT] == "San Diego"


def test_decision_model_drop_also_covers_the_augmenters_copy_of_the_span() -> None:
    row = _admitted_row(
        "Alice",
        augmented=[{"value": "Alice", "context_after": "", "label": "first_name"}],
        decider=_FakeDecider(keep={"Alice": 0.1}),
    )
    merge_and_build_candidates(row)
    finalize_entities(row)

    assert row[COL_ADMITTED_CANDIDATES] == {"candidates": []}
    assert row[COL_DETECTED_ENTITIES]["entities"] == []


def test_kept_augmenter_observation_reaches_final_entities() -> None:
    row = _admitted_row(
        "Alice met Bob",
        "Alice",
        augmented=[{"value": "Bob", "context_before": "met ", "context_after": "", "label": "first_name"}],
    )
    merge_and_build_candidates(row)
    finalize_entities(row)

    assert [(item["value"], item["source"]) for item in row[COL_DETECTED_ENTITIES]["entities"]] == [
        ("Alice", "detector"),
        ("Bob", "augmenter"),
    ]


def test_admit_validation_decisions_only_publishes_admission_results() -> None:
    row = _seed_row("Alice")
    _decide(row)
    input_columns = set(row)

    result = admit_validation_decisions(row)

    assert set(result) - input_columns == {COL_ADMISSION_RESULTS}
    admissions = AdmissionResults.model_validate(result[COL_ADMISSION_RESULTS])
    assert len(admissions.results) == 1
    assert (
        admissions.results[0].observation_ref
        == DetectionResult.model_validate(row[COL_SEED_DETECTION_RESULT]).observations[0].ref
    )
    assert admissions.results[0].effective_label == "first_name"


def test_admission_transform_forwards_configured_label_policy() -> None:
    row = _seed_row("San Diego", label="country")
    _decide(
        row,
        _FakeDecider(keep={}, labels={"San Diego": {"country": 0.1, "city": 0.9}}),
        allowed=["country", "city"],
        excluded=["city"],
    )
    config = DetectionTransformConfig(
        name=COL_ADMISSION_RESULTS,
        operation=DetectionTransformOperation.ADMIT_VALIDATION_DECISIONS,
        allowed_entity_labels=["country", "city"],
        excluded_entity_labels=["city"],
    )
    generator = DetectionTransformGenerator(config, resource_provider=Mock())

    result = generator.generate(row)

    admissions = AdmissionResults.model_validate(result[COL_ADMISSION_RESULTS])
    assert admissions.results[0].status is AdmissionStatus.rejected


@pytest.mark.parametrize("column", [COL_SEED_DETECTION_RESULT, COL_VALIDATION_INVENTORIES, COL_VALIDATION_DECISIONS])
def test_admit_validation_decisions_requires_lifecycle_columns(column: str) -> None:
    row = _seed_row("Alice")
    _decide(row)
    del row[column]

    with pytest.raises(KeyError, match=column):
        admit_validation_decisions(row)


def test_admission_projection_uses_source_value_not_model_echo() -> None:
    row = _seed_row("Alice")
    _decide(row)
    row[COL_VALIDATION_DECISIONS]["responses"][0]["decisions"][0]["value"] = 42

    admit_validation_decisions(row)
    input_columns = set(row)
    apply_validation_to_seed_entities(row)
    assert set(row) - input_columns == {COL_ADMITTED_CANDIDATES, COL_SEED_ENTITIES_JSON, COL_INITIAL_TAGGED_TEXT}

    entity = json.loads(row[COL_SEED_ENTITIES_JSON])[0]
    assert (entity["value"], entity["label"], entity["start_position"], entity["end_position"]) == (
        "Alice",
        "first_name",
        0,
        5,
    )


def test_finalize_entities_does_not_require_merged_entities() -> None:
    row: dict[str, Any] = {COL_TEXT: "Alice works at Acme.", COL_RECONCILED_CANDIDATES: {"candidates": []}}
    result = finalize_entities(row)
    assert result[COL_DETECTED_ENTITIES] == {"entities": []}


def test_merge_requires_admitted_candidates() -> None:
    with pytest.raises(KeyError, match=COL_ADMITTED_CANDIDATES):
        merge_and_build_candidates({COL_TEXT: "Alice"})


def test_finalize_requires_reconciled_candidates() -> None:
    with pytest.raises(KeyError, match=COL_RECONCILED_CANDIDATES):
        finalize_entities({COL_TEXT: "Alice", COL_MERGED_ENTITIES: {"entities": []}})
