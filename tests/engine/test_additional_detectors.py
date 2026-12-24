# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Additional entity detectors: one call per detector, combined before the one validation pass."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pandas as pd
import pytest
from data_designer.config.column_configs import LLMTextColumnConfig
from data_designer.config.models import ModelConfig
from data_designer.engine.models.clients import factory as client_factory
from data_designer.engine.models.clients.types import AssistantMessage, ChatCompletionRequest, ChatCompletionResponse
from data_designer.interface.data_designer import DataDesigner

from anonymizer.config.anonymizer_config import Detect
from anonymizer.config.models import DetectionModelSelection
from anonymizer.config.regex import BuiltinRegex
from anonymizer.engine.constants import (
    COL_DETECTED_ENTITIES,
    COL_DETECTOR_ORIGINS,
    COL_DETECTOR_VIEW_ATTEMPTS,
    COL_RAW_DETECTED,
    COL_SEED_DETECTION_RESULT,
    COL_TEXT,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.custom_columns import combine_detector_outputs
from anonymizer.engine.detection.detection_workflow import EntityDetectionWorkflow, detector_raw_column
from anonymizer.engine.ndd.adapter import NddAdapter
from anonymizer.engine.ndd.model_loader import load_default_model_selection, validate_model_alias_references
from anonymizer.engine.workflow_columns.detection.config import (
    DetectionTransformConfig,
    DetectionTransformOperation,
    ViewDetectionConfig,
)
from tests.conftest import detection_context
from tests.scripted_models import PROVIDER, model

_DETECTOR = "scripted-detector"
_TRACER = "scripted-tracer"
_VALIDATOR = "scripted-validator"
_AUGMENTER = "scripted-augmenter"


def _selection(*extra: str) -> DetectionModelSelection:
    return DetectionModelSelection(
        entity_detector=_DETECTOR,
        entity_validator=[_VALIDATOR],
        entity_augmenter=_AUGMENTER,
        latent_detector=_AUGMENTER,
        additional_entity_detectors=list(extra),
    )


def _models() -> list[ModelConfig]:
    return [model(_DETECTOR), model(_TRACER), model(_VALIDATOR), model(_AUGMENTER)]


def _spec(detect: Detect, *extra: str) -> tuple[list[ModelConfig], list[Any]]:
    context = detection_context(_models(), _selection(*extra))
    return EntityDetectionWorkflow(adapter=Mock())._build_detection_spec(options=detect.resolve(), context=context)


def _entity(text: str, label: str, start: int, score: float = 0.9) -> dict[str, Any]:
    return {"text": text, "label": label, "start": start, "end": start + len(text), "score": score}


def _placed(*values: tuple[str, int]) -> str:
    """A text holding each value at its offset, spaces elsewhere."""
    chars = [" "] * max(start + len(value) for value, start in values)
    for value, start in values:
        chars[start : start + len(value)] = value
    return "".join(chars)


# --- model selection ---------------------------------------------------------------------------------------------------


def test_additional_detectors_default_to_none() -> None:
    assert load_default_model_selection().detection.additional_entity_detectors == []


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, []), ("a", ["a"]), (["a", " b ", "a", ""], ["a", "b"]), (("a",), ["a"])],
)
def test_additional_detectors_normalize(value: object, expected: list[str]) -> None:
    assert (
        _selection()
        .model_copy()
        .model_validate({**_selection().model_dump(), "additional_entity_detectors": value})
        .additional_entity_detectors
        == expected
    )


def test_unknown_additional_detector_alias_is_reported() -> None:
    selection = load_default_model_selection().model_copy(update={"detection": _selection("not-in-pool")})

    with pytest.raises(ValueError, match=r"detection\.additional_entity_detectors\[0\]='not-in-pool'"):
        validate_model_alias_references(_models(), selection)


# --- workflow spec -----------------------------------------------------------------------------------------------------


def test_without_additional_detectors_the_spec_has_one_detector_call() -> None:
    model_configs, columns = _spec(Detect(entity_labels=["first_name", "city"]))

    detectors = [c for c in columns if isinstance(c, (LLMTextColumnConfig, ViewDetectionConfig))]
    assert [(c.name, c.model_alias) for c in detectors] == [(COL_RAW_DETECTED, _DETECTOR)]
    tracer = next(c for c in model_configs if c.alias == _TRACER)
    assert tracer.inference_parameters.extra_body is None  # untouched when it is not a detector
    assert not any(isinstance(c, DetectionTransformConfig) and c.name == COL_RAW_DETECTED for c in columns)


def test_additional_detectors_get_one_column_each_and_one_validation_pass() -> None:
    model_configs, columns = _spec(Detect(entity_labels=["first_name", "email"], gliner_threshold=0.4), _TRACER)

    detectors = [c for c in columns if isinstance(c, (LLMTextColumnConfig, ViewDetectionConfig))]
    assert [(c.name, c.model_alias) for c in detectors] == [
        (detector_raw_column(0, _DETECTOR), _DETECTOR),
        (detector_raw_column(1, _TRACER), _TRACER),
    ]
    for alias in (_DETECTOR, _TRACER):
        body = next(c for c in model_configs if c.alias == alias).inference_parameters.extra_body or {}
        assert body["labels"] == ["email", "first_name"] and body["threshold"] == 0.4
    combine = next(c for c in columns if c.name == COL_RAW_DETECTED)
    assert isinstance(combine, DetectionTransformConfig)
    assert combine.operation == DetectionTransformOperation.COMBINE_DETECTOR_OUTPUTS
    assert combine.required_columns == [COL_TEXT, *(c.name for c in detectors)]
    assert combine.allowed_entity_labels == ["email", "first_name"]
    assert sum(1 for c in columns if c.column_type == "anonymizer-chunked-validation") == 1


def test_detector_column_names_are_unique_and_safe() -> None:
    assert detector_raw_column(1, "pii-tracer/v1.2") == "_raw_detected_entities__1_pii_tracer_v1_2"
    assert detector_raw_column(1, "a") != detector_raw_column(2, "a")


def test_the_main_detector_listed_again_runs_once() -> None:
    _, columns = _spec(Detect(entity_labels=["first_name"]), _DETECTOR)

    assert [c.name for c in columns if isinstance(c, (LLMTextColumnConfig, ViewDetectionConfig))] == [COL_RAW_DETECTED]


def test_only_regex_constrained_labels_disable_every_detector() -> None:
    detect = Detect(entity_labels=["email"], regex_rules=[BuiltinRegex(label="email", detect_additional_matches=False)])
    _, columns = _spec(detect, _TRACER)

    detectors = [c for c in columns if isinstance(c, (LLMTextColumnConfig, ViewDetectionConfig))]
    assert len(detectors) == 1 and detectors[0].name == COL_RAW_DETECTED
    assert isinstance(detectors[0], ViewDetectionConfig) and not detectors[0].enabled
    assert detectors[0].get_model_aliases() == detectors[0].side_effect_columns == []


def test_combine_config_survives_export_round_trip() -> None:
    _, columns = _spec(Detect(entity_labels=["first_name"]), _TRACER)

    combine = next(c for c in columns if c.name == COL_RAW_DETECTED)
    restored = DetectionTransformConfig.model_validate(combine.model_dump(mode="json"))
    assert restored == combine
    assert restored.required_columns == [COL_TEXT, detector_raw_column(0, _DETECTOR), detector_raw_column(1, _TRACER)]


# --- fan-in ------------------------------------------------------------------------------------------------------------


def test_combine_maps_native_labels_and_keeps_one_copy_of_an_identical_span() -> None:
    row = {
        COL_TEXT: _placed(("Jordan", 0), ("Paris", 20)),
        "a": json.dumps({"entities": [_entity("Jordan", "first_name", 0, 0.6), _entity("Paris", "city", 20, 0.5)]}),
        "b": json.dumps(
            {"entities": [_entity("Jordan", "private_person", 0, 0.8), _entity("Jordan", "country", 0, 0.4)]}
        ),
    }

    combined = json.loads(combine_detector_outputs(row, detector_raw_columns=["a", "b"])[COL_RAW_DETECTED])["entities"]

    assert [(e["text"], e["label"], e["score"]) for e in combined] == [
        ("Jordan", "first_name", 0.8),  # private_person -> first_name, same span: higher score, first position
        ("Paris", "city", 0.5),
        ("Jordan", "country", 0.4),  # same span, different label: both kept for the validator to decide
    ]


def test_combine_keeps_unmapped_labels_and_drops_out_of_scope_ones() -> None:
    row = {
        COL_TEXT: _placed(("a@b.co", 0), ("Ann", 10), ("2020-01-01", 20), ("X-9", 40)),
        "a": json.dumps(
            {
                "entities": [
                    _entity("a@b.co", "private_email", 0),
                    _entity("Ann", "private_person", 10),
                    _entity("2020-01-01", "private_date", 20),
                    _entity("X-9", "ticket_id", 40),
                ]
            }
        ),
    }

    permissive = combine_detector_outputs(dict(row), detector_raw_columns=["a"], excluded_entity_labels=["date"])
    strict = combine_detector_outputs(
        dict(row), detector_raw_columns=["a"], allowed_entity_labels=["email", "first_name"]
    )

    labels = lambda r: [e["label"] for e in json.loads(r[COL_RAW_DETECTED])["entities"]]
    assert labels(permissive) == ["email", "first_name", "ticket_id"]
    assert labels(strict) == ["email", "first_name"]


def test_a_full_name_split_by_another_detector_is_dropped_and_kept_otherwise() -> None:
    text = "Dr. Jordan Lee met Ann Kim."
    gliner = {"entities": [_entity("Jordan", "first_name", 4), _entity("Lee", "last_name", 11)]}
    tracer = {"entities": [_entity("Jordan Lee", "private_person", 4), _entity("Ann Kim", "private_person", 19)]}
    row = {COL_TEXT: text, "a": json.dumps(gliner), "b": json.dumps(tracer)}

    combined = json.loads(combine_detector_outputs(row, detector_raw_columns=["a", "b"])[COL_RAW_DETECTED])

    assert [(e["text"], e["label"]) for e in combined["entities"]] == [
        ("Jordan", "first_name"),
        ("Lee", "last_name"),
        ("Ann Kim", "first_name"),  # GLiNER missed this name: the tracer's span is kept
    ]


_PRECISE = _entity("Jordan Lee", "first_name", 0, 0.98)
_PARTS = [_entity("Jordan", "first_name", 0), _entity("Lee", "last_name", 7)]
_COARSE = _entity("Jordan Lee", "private_person", 0, 0.11)


@pytest.mark.parametrize("order", [["precise", "parts", "coarse"], ["coarse", "parts", "precise"]])
def test_a_coarse_full_name_does_not_remove_an_independent_report_of_the_same_span(order: list[str]) -> None:
    replies = {"precise": [_PRECISE], "parts": _PARTS, "coarse": [_COARSE]}
    row = {COL_TEXT: "Jordan Lee called.", **{c: json.dumps({"entities": replies[c]}) for c in order}}

    combined = json.loads(combine_detector_outputs(row, detector_raw_columns=order)[COL_RAW_DETECTED])["entities"]

    assert sorted((e["text"], e["label"], e["score"]) for e in combined) == [
        ("Jordan", "first_name", 0.9),
        ("Jordan Lee", "first_name", 0.98),  # the precise report keeps its eligibility
        ("Lee", "last_name", 0.9),
    ]


@pytest.mark.parametrize("order", [["parts", "coarse"], ["coarse", "parts"]])
def test_a_coarse_full_name_with_no_independent_report_is_replaced_by_its_parts(order: list[str]) -> None:
    replies = {"parts": _PARTS, "coarse": [_COARSE]}
    row = {COL_TEXT: "Jordan Lee called.", **{c: json.dumps({"entities": replies[c]}) for c in order}}

    combined = json.loads(combine_detector_outputs(row, detector_raw_columns=order)[COL_RAW_DETECTED])["entities"]

    assert sorted((e["text"], e["label"]) for e in combined) == [("Jordan", "first_name"), ("Lee", "last_name")]


@pytest.mark.parametrize("order", [["a", "b"], ["b", "a"]])
@pytest.mark.parametrize("blank_score", [0.98, 0.1])
def test_combine_a_blank_duplicate_never_erases_a_usable_report(order: list[str], blank_score: float) -> None:
    usable = _entity("Jordan", "first_name", 3, 0.9)
    replies = {"a": [usable], "b": [{**_entity("Jordan", "first_name", 3, blank_score), "text": ""}]}
    row = {COL_TEXT: "Hi Jordan Lee.", **{c: json.dumps({"entities": replies[c]}) for c in order}}

    combined = json.loads(combine_detector_outputs(row, detector_raw_columns=order)[COL_RAW_DETECTED])["entities"]

    assert combined == [usable]


@pytest.mark.parametrize("order", [["a", "b"], ["b", "a"]])
def test_combine_two_valid_reports_still_merge_once(order: list[str]) -> None:
    replies = {"a": [_entity("Jordan", "first_name", 3, 0.9)], "b": [_entity("Jordan", "first_name", 3, 0.98)]}
    row = {COL_TEXT: "Hi Jordan Lee.", **{c: json.dumps({"entities": replies[c]}) for c in order}}

    combined = json.loads(combine_detector_outputs(row, detector_raw_columns=order)[COL_RAW_DETECTED])["entities"]

    assert [(e["text"], e["score"]) for e in combined] == [("Jordan", 0.98)]


@pytest.mark.parametrize("order", [["a", "b"], ["b", "a"]])
@pytest.mark.parametrize("mismatch_score", [0.98, 0.1])
def test_combine_a_source_mismatch_raises_whatever_its_score(order: list[str], mismatch_score: float) -> None:
    replies = {
        "a": [_entity("Jordan", "first_name", 3, 0.9)],
        "b": [{**_entity("Jordan", "first_name", 3, mismatch_score), "text": "Dorian"}],
    }
    row = {COL_TEXT: "Hi Jordan Lee.", **{c: json.dumps({"entities": replies[c]}) for c in order}}

    with pytest.raises(ValueError, match=r"does not match the source span at offsets \[3, 9\)"):
        combine_detector_outputs(row, detector_raw_columns=order)


def test_combine_tolerates_empty_and_malformed_output() -> None:
    row = {
        COL_TEXT: _placed(("Ann", 3)),
        "a": "",
        "b": "not json",
        "c": {"entities": [_entity("Ann", "first_name", 3), {"label": None}]},
    }

    combined = json.loads(combine_detector_outputs(row, detector_raw_columns=["a", "b", "c"])[COL_RAW_DETECTED])

    assert [e["text"] for e in combined["entities"]] == ["Ann"]


# --- end to end through DataDesigner -----------------------------------------------------------------------------------

_TEXT = "Jordan Lee wrote from jlee@example.com."
_REPLIES = {
    _DETECTOR: {"entities": [_entity("Jordan", "first_name", 0), _entity("Lee", "last_name", 7)]},
    # A fixed-taxonomy detector: full name and email in its own labels.
    _TRACER: {
        "entities": [_entity("Jordan Lee", "private_person", 0), _entity("jlee@example.com", "private_email", 22)]
    },
}


class _Client:
    """Detectors answer by alias; the validator keeps every candidate; the augmenter adds none."""

    def __init__(self, alias: str, log: dict[str, list[ChatCompletionRequest]]) -> None:
        self._alias = alias
        self._log = log

    def _reply(self, request: ChatCompletionRequest) -> str:
        self._log[self._alias].append(request)
        if self._alias in _REPLIES:
            return json.dumps(_REPLIES[self._alias])
        if self._alias == _VALIDATOR:
            prompt = json.dumps(request.messages, default=str)
            ids = re.findall(r"'id': '([^']+)', 'conflict_group_id'", prompt)
            return json.dumps(
                {"decisions": [{"id": i, "decision": "keep", "proposed_label": None, "reason": "test"} for i in ids]}
            )
        return '```json\n{"entities": []}\n```'

    def completion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        return ChatCompletionResponse(message=AssistantMessage(content=self._reply(request)))

    async def acompletion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        return self.completion(request)

    def supports_chat_completion(self) -> bool:
        return True

    def close(self) -> None:
        return None

    async def aclose(self) -> None:
        return None


def test_additional_detector_runs_once_per_record_and_its_candidates_are_validated_with_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log: dict[str, list[ChatCompletionRequest]] = defaultdict(list)

    def create_model_client(model_config: ModelConfig, *args: Any, **kwargs: Any) -> _Client:
        return _Client(model_config.alias, log)

    monkeypatch.setattr(client_factory, "create_model_client", create_model_client)
    adapter = NddAdapter(data_designer=DataDesigner(artifact_path=tmp_path, model_providers=[PROVIDER]))
    frame = pd.DataFrame({COL_TEXT: [_TEXT], RECORD_ID_COLUMN: ["r0"]})

    result = EntityDetectionWorkflow(adapter=adapter).detect_and_validate_entities(
        frame,
        options=Detect().resolve(),
        context=detection_context(_models(), _selection(_TRACER)),
    )

    assert result.failed_records == []
    assert len(log[_DETECTOR]) == len(log[_TRACER]) == len(log[_VALIDATOR]) == 1
    entities = {(e["value"], e["label"]) for e in result.dataframe[COL_DETECTED_ENTITIES].iloc[0]["entities"]}
    # The tracer's email is new; its full-name span is dropped because GLiNER already split the name into parts.
    assert entities == {("Jordan", "first_name"), ("Lee", "last_name"), ("jlee@example.com", "email")}
    assert detector_raw_column(1, _TRACER) in result.dataframe.columns

    row = result.dataframe.iloc[0]
    assert [json.loads(row[f"{COL_DETECTOR_VIEW_ATTEMPTS}__{i}__reads"])[0]["support"] for i in (0, 1)] == [[0, 1], [2]]


def test_reads_point_to_seed_observations_after_screening_deduplication_and_sorting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        _REPLIES,
        _DETECTOR,
        {
            "entities": [
                _entity("Lee", "last_name", 7),
                _entity("Jordan", "", 0),
                _entity("wrote", "city", 11),
                _entity("Jordan Lee", "private_person", 0),
            ]
        },
    )
    monkeypatch.setitem(_REPLIES, _TRACER, {"entities": [*_PARTS, _PRECISE]})
    monkeypatch.setattr(
        client_factory, "create_model_client", lambda cfg, *args, **kwargs: _Client(cfg.alias, defaultdict(list))
    )
    adapter = NddAdapter(data_designer=DataDesigner(artifact_path=tmp_path, model_providers=[PROVIDER]))
    frame = pd.DataFrame({COL_TEXT: [_TEXT], RECORD_ID_COLUMN: ["r0"]})
    result = EntityDetectionWorkflow(adapter=adapter).detect_and_validate_entities(
        frame,
        options=Detect(entity_labels=["first_name", "last_name"]).resolve(),
        context=detection_context(_models(), _selection(_TRACER)),
    )
    assert not result.failed_records
    row = result.dataframe.iloc[0]
    assert [o["value"] for o in row[COL_SEED_DETECTION_RESULT]["observations"]] == ["Jordan", "Jordan Lee", "Lee"]
    # The independent full name survives but the coarse origin has no support for it.
    assert [json.loads(row[f"{COL_DETECTOR_VIEW_ATTEMPTS}__{i}__reads"])[0]["support"] for i in (0, 1)] == [
        [2],
        [0, 1, 2],
    ]


@pytest.mark.parametrize("order", [["a", "b"], ["b", "a"]])
def test_aliases_share_trimmed_geometry_and_finite_score_ranking(order: list[str]) -> None:
    padded = {**_entity(" Jordan ", "private_person", 2), "start": "2", "score": "0.95"}
    narrow = _entity("Jordan", "first_name", 3, 0.8)
    city = _entity("Jordan", "city", 3, 0.5)
    row = {COL_TEXT: "Hi Jordan Lee.", "a": {"entities": [narrow, city]}, "b": {"entities": [padded]}}
    merged = combine_detector_outputs(row, detector_raw_columns=order)
    assert json.loads(merged[COL_RAW_DETECTED])["entities"] == [{**padded, "label": "first_name"}, city]
    support = {"a": {"0": 0, "1": 1}, "b": {"0": 0}}
    assert json.loads(merged[COL_DETECTOR_ORIGINS]) == [support[key] for key in order]
