# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from data_designer.engine.models.recipes.response_recipes import PydanticResponseRecipe
from pydantic import ValidationError

from anonymizer.config.anonymizer_config import Detect
from anonymizer.config.regex import RegexRule
from anonymizer.engine.constants import (
    AUGMENTATION_DETECTION_RESULT_ID,
    COL_ADMITTED_CANDIDATES,
    COL_AUGMENTATION_DETECTION_RESULT,
    COL_AUGMENTED_ENTITIES,
    COL_DETECTED_ENTITIES,
    COL_INITIAL_TAGGED_TEXT,
    COL_MERGED_ENTITIES,
    COL_RECONCILED_CANDIDATES,
    COL_SEED_ENTITIES_JSON,
    COL_TAG_NOTATION,
    COL_TEXT,
    RECORD_ID_COLUMN,
    SEED_DETECTION_RESULT_ID,
)
from anonymizer.engine.detection.augmentation import (
    augment_row_async,
    parse_response,
    place_proposals,
)
from anonymizer.engine.detection.candidates import materialize_admitted_candidates
from anonymizer.engine.detection.custom_columns import finalize_entities, merge_and_build_candidates
from anonymizer.engine.detection.detect_step import UnlocatedCount
from anonymizer.engine.detection.detection_prompts import _get_augment_prompt
from anonymizer.engine.detection.detection_workflow import _DetectionLabelScope
from anonymizer.engine.detection.postprocess import EntitySpan, TagNotation, build_conflict_aware_tagged_text
from anonymizer.engine.schemas import (
    AcceptedOrigin,
    AdmissionReason,
    AdmissionResult,
    AdmissionResults,
    AdmissionRoute,
    AdmissionStatus,
    AdmittedCandidate,
    AdmittedCandidates,
    AugmenterResponse,
    DetectionResult,
    EffectiveLabelPolicy,
    ObservationRef,
    Placement,
    SourceTextRef,
    SourceView,
)


def _validator_keeps(row: dict[str, Any]) -> None:
    """Admit the augmenter's observations as if the validator kept each one, adding them to the row's admitted
    candidates: the augmenter has no admission of its own."""
    detection = DetectionResult.model_validate(row[COL_AUGMENTATION_DETECTION_RESULT])
    admissions = AdmissionResults(
        results=tuple(
            AdmissionResult(
                observation_ref=o.ref,
                route=AdmissionRoute.llm_validation,
                status=AdmissionStatus.accepted,
                effective_label=o.label,
                reason=AdmissionReason.validator_keep,
            )
            for o in detection.observations
        )
    )
    added = materialize_admitted_candidates(
        canonical_text=str(row[COL_TEXT]), detection_result=detection, admission_results=admissions
    )
    seeds = AdmittedCandidates.model_validate(row.get(COL_ADMITTED_CANDIDATES, {"candidates": []})).candidates
    row[COL_ADMITTED_CANDIDATES] = AdmittedCandidates(candidates=(*seeds, *added)).model_dump(mode="json")


def _ground_augmentation_items(*, canonical_text: str, source_view: SourceView, output: AugmenterResponse) -> Any:
    """Parse ``output`` with no label scope and place it in ``canonical_text``, with no seeds."""
    policy = EffectiveLabelPolicy.from_labels(allowed_labels=None, excluded_labels=[])
    parsed = parse_response(output, policy=policy)
    return place_proposals(canonical_text=canonical_text, source_view=source_view, parsed=parsed, seed_values=())


@pytest.mark.parametrize("extras", [{"confidence": 0.9}, {"failure_categories": ["non_verbatim_context"]}])
def test_augmentation_parser_ignores_unknown_fields_before_grounding(extras: dict[str, Any]) -> None:
    entity = {"value": "Alice", "label": "first_name"}
    recipe = PydanticResponseRecipe(data_type=AugmenterResponse)
    output = recipe.parse(json.dumps({"entities": [{**entity, **extras}], "decisions": []}))

    assert isinstance(output, AugmenterResponse)
    assert output.model_dump() == {"entities": [{**entity, "context_before": "", "context_after": ""}]}
    text = "Ask Alice now"
    grounded = _ground_augmentation_items(canonical_text=text, source_view=_view(text), output=output)
    assert len(grounded.occurrences) == 1


@pytest.mark.parametrize("entity", [{"value": 123, "label": "first_name"}, {"value": "Alice", "label": ["x"]}])
def test_augmentation_schema_still_rejects_invalid_known_fields(entity: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        AugmenterResponse.model_validate({"entities": [{**entity, "confidence": 0.9}]})


class _FakeFacade:
    def __init__(self, responses: list[AugmenterResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> tuple[AugmenterResponse, list[Any]]:
        self.calls.append(kwargs)
        return self.responses.pop(0), []

    async def agenerate(self, **kwargs: Any) -> tuple[AugmenterResponse, list[Any]]:
        return self.generate(**kwargs)


def _view(text: str) -> SourceView:
    return SourceView(
        source_text_ref=SourceTextRef(record_id="record-1", field_id=COL_TEXT),
        start_position=0,
        end_position=len(text),
    )


def _output(*entities: dict[str, str]) -> AugmenterResponse:
    return AugmenterResponse.model_validate({"entities": list(entities)})


def _run_augmentation(
    row: dict[str, Any],
    facade: _FakeFacade,
    *,
    allowed_entity_labels: tuple[str, ...] = ("first_name",),
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "row": row,
        "prompt_template": "Source: {{ __nemo_anonymizer_text_input__ }}",
        "model_alias": "augmenter-model",
        "facade": facade,
        "allowed_entity_labels": list(allowed_entity_labels),
        "excluded_entity_labels": [],
    }
    return asyncio.run(augment_row_async(**kwargs))


@pytest.mark.parametrize(
    ("bounds", "has_groups"),
    [([], False), ([(0, 5)], False), ([(0, 5), (5, 11)], False), ([(0, 5), (3, 11)], True), ([(0, 11), (6, 11)], True)],
)
def test_plain_prompt_ignores_seed_spans_and_preserves_literal_source(
    bounds: list[tuple[int, int]], has_groups: bool
) -> None:
    text = "Santa Clara mentions the literal NAGROUP_g99."
    seeds = [
        EntitySpan(f"s{index}", text[start:end], "city", start, end, 0.9, "detector")
        for index, (start, end) in enumerate(bounds)
    ]
    facade = _FakeFacade([_output()])
    row: dict[str, Any] = {
        RECORD_ID_COLUMN: "record-1",
        COL_TEXT: text,
        COL_INITIAL_TAGGED_TEXT: build_conflict_aware_tagged_text(text, seeds),
        COL_SEED_ENTITIES_JSON: json.dumps([seed.as_dict() for seed in seeds]),
        COL_TAG_NOTATION: TagNotation.xml.value,
    }
    kwargs: dict[str, Any] = {
        "row": row,
        "prompt_template": _get_augment_prompt(data_summary=None, labels=["city", "first_name", "last_name"]),
        "model_alias": "augmenter-model",
        "facade": facade,
        "allowed_entity_labels": None,
        "excluded_entity_labels": [],
    }
    result = asyncio.run(augment_row_async(**kwargs))
    prompt = facade.calls[0]["prompt"]
    assert "A tag named NAGROUP_gN" not in prompt
    assert "never return it as a label" not in prompt
    assert "Already-detected entities:" not in prompt
    assert f"Input text: {text}" in prompt
    assert "has_overlap_groups" not in result
    assert "NAGROUP_g99" in prompt  # Literal source content is still present, but does not enable the rule.


@pytest.mark.parametrize("value", [" Alice", "Alice ", " Alice ", "\tAlice\n"])
def test_value_edge_whitespace_is_not_part_of_the_span(value: str) -> None:
    text = f"Ask {value} now"
    output = _output({"value": value, "label": "first_name"})
    facade = _FakeFacade([output])
    row = _run_augmentation({RECORD_ID_COLUMN: "record-1", COL_TEXT: text}, facade)
    assert len(facade.calls) == 1
    observations = DetectionResult.model_validate(row[COL_AUGMENTATION_DETECTION_RESULT]).observations
    start = text.index("Alice")
    assert [(item.value, item.start_position, item.end_position) for item in observations] == [
        ("Alice", start, start + 5)
    ]
    grounded = AugmenterResponse.model_validate(row[COL_AUGMENTED_ENTITIES]).entities[0]
    assert grounded.value == "Alice"
    assert output.entities[0].value == value


def test_whitespace_only_value_is_dropped_without_a_correction() -> None:
    text = "Ask   now"
    result = _ground_augmentation_items(
        canonical_text=text,
        source_view=_view(text),
        output=_output({"value": "   ", "label": "first_name"}),
    )
    assert result.grounded_entities.entities == []
    assert result.occurrences == ()


@pytest.mark.parametrize("excluded", [[], ["first_name"]])
def test_augmentation_publishes_its_detection_result_and_admissions(excluded: list[str]) -> None:
    text = "Ask May now"
    output = _output({"value": "May", "label": "first_name"})
    row = asyncio.run(
        augment_row_async(
            row={RECORD_ID_COLUMN: "record-1", COL_TEXT: text},
            facade=_FakeFacade([output]),
            prompt_template="Source: {{ __nemo_anonymizer_text_input__ }}",
            model_alias="augmenter-model",
            allowed_entity_labels=["first_name"],
            excluded_entity_labels=excluded,
        )
    )

    result = DetectionResult.model_validate(row[COL_AUGMENTATION_DETECTION_RESULT])
    assert result.source_view == _view(text)
    assert result.detection_result_id == AUGMENTATION_DETECTION_RESULT_ID
    assert AUGMENTATION_DETECTION_RESULT_ID != SEED_DETECTION_RESULT_ID
    # An excluded label is dropped when the reply is parsed, so it never becomes an observation.
    assert [o.admission_route for o in result.observations] == ([] if excluded else [AdmissionRoute.llm_validation])


def test_grounding_materializes_every_exact_occurrence() -> None:
    text = "She told May to stop laughing. They told May to stop laughing again."
    output = _output({"value": "May", "label": "first_name"})

    result = _ground_augmentation_items(
        canonical_text=text,
        source_view=_view(text),
        output=output,
    )

    assert [(text[item.span.slice], item.span.start, item.span.end) for item in result.occurrences] == [
        ("May", 9, 12),
        ("May", 41, 44),
    ]


def test_a_value_no_tier_finds_is_unlocated_and_a_seed_value_known() -> None:
    text = "Ask May now"
    output = _output({"value": "MAY", "label": "first_name"}, {"value": "Ask now", "label": "city"})
    policy = EffectiveLabelPolicy.from_labels(allowed_labels=None, excluded_labels=[])
    result = place_proposals(
        canonical_text=text, source_view=_view(text), parsed=parse_response(output, policy=policy), seed_values={"MAY"}
    )
    assert result.occurrences == ()
    assert [(item.value, item.placement) for item in result.grounded_entities.entities] == [
        ("MAY", Placement.known),
        ("Ask now", Placement.unlocated),
    ]


def test_an_unlocated_reply_makes_one_call_and_no_observation() -> None:
    invalid = _output({"value": "MAY", "label": "first_name"})
    facade = _FakeFacade([invalid, invalid])
    result = _run_augmentation({RECORD_ID_COLUMN: "record-1", COL_TEXT: "Ask May now"}, facade)
    assert len(facade.calls) == 1
    assert [item["placement"] for item in result[COL_AUGMENTED_ENTITIES]["entities"]] == ["unlocated"]
    assert DetectionResult.model_validate(result[COL_AUGMENTATION_DETECTION_RESULT]).observations == ()


def test_ungroundable_augmentation_preserves_admitted_gliner_candidates_through_merge() -> None:
    text = "Ask May now"
    ref = ObservationRef(detection_result_id=SEED_DETECTION_RESULT_ID, observation_id="o1")
    seed = AdmittedCandidate(
        source_text_ref=_view(text).source_text_ref,
        value="May",
        label="first_name",
        start_position=4,
        end_position=7,
        lineage=(ref,),
        accepted_origins=(
            AcceptedOrigin(
                observation_ref=ref,
                source_kind="initial_detector",
                source_instance="gliner",
                route=AdmissionRoute.llm_validation,
            ),
        ),
        has_fallback_protection=False,
    )
    row: dict[str, Any] = {
        RECORD_ID_COLUMN: "record-1",
        COL_TEXT: text,
        COL_ADMITTED_CANDIDATES: AdmittedCandidates(candidates=(seed,)).model_dump(mode="json"),
    }
    invalid = _output({"value": "MAY", "label": "first_name"})
    _run_augmentation(row, _FakeFacade([invalid, invalid]))
    _validator_keeps(row)
    merge_and_build_candidates(row)
    assert AdmittedCandidates.model_validate(row[COL_RECONCILED_CANDIDATES]).candidates == (seed,)
    assert [
        (item["value"], item["start_position"], item["end_position"]) for item in row[COL_MERGED_ENTITIES]["entities"]
    ] == [("May", 4, 7)]


@pytest.mark.parametrize("failure_kind", ["transport", "schema"])
def test_real_augmentation_failures_still_raise(failure_kind: str) -> None:
    class FailingFacade(_FakeFacade):
        def generate(self, **kwargs: Any) -> tuple[AugmenterResponse, list[Any]]:
            if failure_kind == "transport":
                raise ConnectionError("transport unavailable")
            return AugmenterResponse.model_validate({"entities": [{"value": 123, "label": "first_name"}]}), []

    with pytest.raises(ConnectionError if failure_kind == "transport" else ValidationError):
        _run_augmentation({RECORD_ID_COLUMN: "record-1", COL_TEXT: "Ask May now"}, FailingFacade([]))


def test_out_of_scope_augmentation_label_is_dropped_at_parse_without_retry() -> None:
    output = _output({"value": "May", "label": "month"})
    facade = _FakeFacade([output])
    row: dict[str, Any] = {RECORD_ID_COLUMN: "record-1", COL_TEXT: "Ask May now"}

    result = _run_augmentation(row, facade)

    assert len(facade.calls) == 1
    assert result[COL_AUGMENTED_ENTITIES]["ineligible"] == 1
    assert DetectionResult.model_validate(result[COL_AUGMENTATION_DETECTION_RESULT]).observations == ()


def _run_configured(detect: Detect, label: str, text: str, value: str) -> tuple[dict[str, Any], list[str]]:
    """Run the augmenter as the detection workflow wires it for ``detect``, with a reply of one pair."""
    scope = _DetectionLabelScope.of(detect.resolve())
    result = asyncio.run(
        augment_row_async(
            row={RECORD_ID_COLUMN: "record-1", COL_TEXT: text},
            prompt_template="Source: {{ __nemo_anonymizer_text_input__ }}",
            model_alias="augmenter-model",
            facade=_FakeFacade([_output({"value": value, "label": label})]),
            allowed_entity_labels=scope.allowed,
            excluded_entity_labels=scope.excluded,
            enabled=bool(scope.model_labels),
            regex_constrained_entity_labels=sorted(scope.regex_constrained_labels),
            configured_entity_labels=scope.labels,
        )
    )
    return result, scope.labels


@pytest.mark.parametrize(
    ("detect", "label", "text", "value"),
    [
        pytest.param(Detect(entity_labels=["patient-id"]), "patient-id", "Seen MRN-482 today", "MRN-482", id="hyphen"),
        pytest.param(Detect(entity_labels=["Patient ID"]), "patient id", "Seen MRN-482 today", "MRN-482", id="space"),
        pytest.param(
            Detect(regex_rules=[RegexRule(label="ticket-id", pattern="TKT-[0-9]+")]),
            "ticket-id",
            "Ref TKT-1 and ZX-77.",
            "ZX-77",
            id="permissive-regex-rule-label",
        ),
    ],
)
def test_a_configured_odd_shaped_label_reaches_the_validator(detect: Detect, label: str, text: str, value: str) -> None:
    result, _ = _run_configured(detect, label, text, value)
    assert result[COL_AUGMENTED_ENTITIES]["ineligible"] == 0
    observations = DetectionResult.model_validate(result[COL_AUGMENTATION_DETECTION_RESULT]).observations
    assert [(o.value, o.label) for o in observations] == [(value, label)]


def test_a_configured_odd_shaped_label_not_in_the_text_raises_the_unlocated_advisory() -> None:
    result, labels = _run_configured(Detect(entity_labels=["patient-id"]), "patient-id", "Seen today", "MRN-999")
    assert [item["placement"] for item in result[COL_AUGMENTED_ENTITIES]["entities"]] == ["unlocated"]
    assert UnlocatedCount.of(result[COL_AUGMENTED_ENTITIES], labels) == UnlocatedCount(1, ("patient-id",))


def test_an_invented_odd_shaped_label_stays_ineligible_in_permissive_mode() -> None:
    result, _ = _run_configured(Detect(), "foo-bar", "Seen MRN-482 today", "MRN-482")
    assert result[COL_AUGMENTED_ENTITIES]["ineligible"] == 1
    assert DetectionResult.model_validate(result[COL_AUGMENTATION_DETECTION_RESULT]).observations == ()


def test_merge_consumes_grounded_augmentation_candidates() -> None:
    output = _output({"value": "May", "label": "first_name"})
    row: dict[str, Any] = {
        RECORD_ID_COLUMN: "record-1",
        COL_TEXT: "Ask May now",
        COL_ADMITTED_CANDIDATES: {"candidates": []},
    }
    _run_augmentation(row, _FakeFacade([output]))

    _validator_keeps(row)
    merge_and_build_candidates(row)

    assert [
        (item["value"], item["start_position"], item["source"]) for item in row[COL_MERGED_ENTITIES]["entities"]
    ] == [("May", 4, "augmenter")]
    assert len(AdmittedCandidates.model_validate(row[COL_RECONCILED_CANDIDATES]).candidates) == 1


def test_finalization_does_not_propagate_equal_values_or_split_full_names() -> None:
    text = "John Smith arrived. Later, John left."
    output = _output(
        {
            "value": "John Smith",
            "label": "full_name",
        }
    )
    row: dict[str, Any] = {
        RECORD_ID_COLUMN: "record-1",
        COL_TEXT: text,
        COL_ADMITTED_CANDIDATES: {"candidates": []},
    }
    _run_augmentation(
        row,
        _FakeFacade([output]),
        allowed_entity_labels=("full_name", "first_name", "last_name"),
    )
    _validator_keeps(row)
    merge_and_build_candidates(row)

    finalize_entities(row)

    assert [
        (item["value"], item["label"], item["start_position"], item["end_position"])
        for item in row[COL_DETECTED_ENTITIES]["entities"]
    ] == [("John Smith", "full_name", 0, 10)]


@pytest.mark.parametrize(
    ("value", "label", "before", "after", "expected_value", "expected_label", "origin_count"),
    [
        ("Clara", "city", "Santa ", " office", "Clara", "city", 2),
        ("Clara", "first_name", "Santa ", " office", "Clara", "city", 1),
        ("Santa Clara", "city", "", " office", "Santa Clara", "city", 1),
    ],
)
def test_plain_rediscovery_uses_shared_reconciliation(
    value: str,
    label: str,
    before: str,
    after: str,
    expected_value: str,
    expected_label: str,
    origin_count: int,
) -> None:
    text = "Santa Clara office"
    ref = ObservationRef(detection_result_id=SEED_DETECTION_RESULT_ID, observation_id="o1")
    seed = AdmittedCandidate(
        source_text_ref=_view(text).source_text_ref,
        value="Clara",
        label="city",
        start_position=6,
        end_position=11,
        lineage=(ref,),
        accepted_origins=(
            AcceptedOrigin(
                observation_ref=ref,
                source_kind="initial_detector",
                source_instance="gliner",
                route=AdmissionRoute.llm_validation,
            ),
        ),
        has_fallback_protection=False,
    )
    row: dict[str, Any] = {
        RECORD_ID_COLUMN: "record-1",
        COL_TEXT: text,
        COL_ADMITTED_CANDIDATES: AdmittedCandidates(candidates=(seed,)).model_dump(mode="json"),
    }
    asyncio.run(
        augment_row_async(
            row=row,
            prompt_template=_get_augment_prompt(data_summary=None, labels=["city", "first_name"]),
            model_alias="augmenter-model",
            facade=_FakeFacade([_output({"value": value, "label": label})]),
            allowed_entity_labels=["city", "first_name"],
            excluded_entity_labels=[],
        )
    )
    _validator_keeps(row)
    merge_and_build_candidates(row)
    finalize_entities(row)
    candidates = AdmittedCandidates.model_validate(row[COL_RECONCILED_CANDIDATES]).candidates
    assert [(item.value, item.label) for item in candidates] == [(expected_value, expected_label)]
    assert len(candidates[0].accepted_origins) == origin_count
    for item in row[COL_DETECTED_ENTITIES]["entities"]:
        assert text[item["start_position"] : item["end_position"]] == item["value"]


@pytest.mark.parametrize("omit_organization", [False, True])
def test_organization_control_omission_is_distinct_from_reconciliation(omit_organization: bool) -> None:
    # Synthetic analogue of the reported Gemma omission; no live-model recall assertion.
    text = "Contact Cedar Labs today."
    output = _output() if omit_organization else _output({"value": "Cedar Labs", "label": "organization"})
    row = asyncio.run(
        augment_row_async(
            row={
                RECORD_ID_COLUMN: "record-1",
                COL_TEXT: text,
                COL_ADMITTED_CANDIDATES: AdmittedCandidates().model_dump(mode="json"),
            },
            prompt_template=_get_augment_prompt(data_summary=None, labels=["organization"]),
            model_alias="augmenter-model",
            facade=_FakeFacade([output]),
            allowed_entity_labels=["organization"],
            excluded_entity_labels=[],
        )
    )
    observations = DetectionResult.model_validate(row[COL_AUGMENTATION_DETECTION_RESULT]).observations
    _validator_keeps(row)
    merge_and_build_candidates(row)
    finalize_entities(row)
    expected = [] if omit_organization else ["Cedar Labs"]
    assert [item.value for item in observations] == expected
    assert [item["value"] for item in row[COL_DETECTED_ENTITIES]["entities"]] == expected


@pytest.mark.parametrize(
    ("label", "mapped"),
    [
        ("full_name", "first_name"),
        ("person_name", "first_name"),
        ("personal_name", "first_name"),
        ("korean_name", "first_name"),
        ("Full Name", "first_name"),
        ("given_name", "first_name"),
        ("family_name", "last_name"),
        ("surname", "last_name"),
    ],
)
def test_a_person_name_variant_label_is_mapped_to_an_allowed_name_class(label: str, mapped: str) -> None:
    result, _ = _run_configured(Detect(), label, "김민준 씨가 전화했다", "김민준")
    assert result[COL_AUGMENTED_ENTITIES]["ineligible"] == 0
    observations = DetectionResult.model_validate(result[COL_AUGMENTATION_DETECTION_RESULT]).observations
    assert [(o.value, o.label) for o in observations] == [("김민준", mapped)]


def test_a_configured_person_name_variant_label_is_not_mapped() -> None:
    result, _ = _run_configured(Detect(entity_labels=["full_name"]), "full_name", "Call Kim Minjun", "Kim Minjun")
    observations = DetectionResult.model_validate(result[COL_AUGMENTATION_DETECTION_RESULT]).observations
    assert [(o.value, o.label) for o in observations] == [("Kim Minjun", "full_name")]


def test_a_person_name_variant_is_not_mapped_to_a_name_class_the_caller_left_out() -> None:
    result, _ = _run_configured(Detect(entity_labels=["email"]), "full_name", "Call Kim Minjun", "Kim Minjun")
    assert result[COL_AUGMENTED_ENTITIES]["ineligible"] == 1
    assert DetectionResult.model_validate(result[COL_AUGMENTATION_DETECTION_RESULT]).observations == ()


@pytest.mark.parametrize("label", ["full_name", "Full Name", "person"])
def test_an_excluded_person_name_variant_label_is_not_mapped(label: str) -> None:
    result, _ = _run_configured(
        Detect(excluded_entity_labels=["full_name", "person"]), label, "Call Kim Minjun", "Kim Minjun"
    )
    assert result[COL_AUGMENTED_ENTITIES]["ineligible"] == 1
    assert DetectionResult.model_validate(result[COL_AUGMENTATION_DETECTION_RESULT]).observations == ()


def test_a_configured_person_name_variant_written_with_a_space_is_not_mapped() -> None:
    result, _ = _run_configured(
        Detect(entity_labels=["full name", "first_name"]), "full_name", "Call Kim Minjun", "Kim Minjun"
    )
    observations = DetectionResult.model_validate(result[COL_AUGMENTATION_DETECTION_RESULT]).observations
    assert [o.label for o in observations] != ["first_name"]
