# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Split detection: one detector call per label group, combined before the one validation pass."""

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

from anonymizer.config.anonymizer_config import Detect, DetectionLabelGroup
from anonymizer.config.models import DetectionModelSelection
from anonymizer.config.regex import BuiltinRegex
from anonymizer.engine.constants import (
    COL_DETECTED_ENTITIES,
    COL_RAW_DETECTED,
    COL_TEXT,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.custom_columns import combine_group_detections
from anonymizer.engine.detection.detection_workflow import (
    EntityDetectionWorkflow,
    group_detector_alias,
    group_raw_detected_column,
)
from anonymizer.engine.ndd.adapter import NddAdapter
from anonymizer.engine.workflow_columns.detection.config import (
    DetectionTransformConfig,
    DetectionTransformOperation,
)
from tests.conftest import detection_context
from tests.scripted_models import PROVIDER, model

_DETECTOR = "scripted-detector"
_VALIDATOR = "scripted-validator"
_AUGMENTER = "scripted-augmenter"
_SELECTION = DetectionModelSelection(
    entity_detector=_DETECTOR,
    entity_validator=[_VALIDATOR],
    entity_augmenter=_AUGMENTER,
    latent_detector=_AUGMENTER,
)
_GROUPS = [
    DetectionLabelGroup(name="person", labels=["first_name", "last_name"]),
    DetectionLabelGroup(name="geo", labels=["city", "country"]),
]


def _spec(detect: Detect) -> tuple[list[ModelConfig], list[Any]]:
    context = detection_context([model(_DETECTOR), model(_VALIDATOR), model(_AUGMENTER)], _SELECTION)
    return EntityDetectionWorkflow(adapter=Mock())._build_detection_spec(options=detect.resolve(), context=context)


def _entity(text: str, label: str, start: int, score: float = 0.9) -> dict[str, Any]:
    return {"text": text, "label": label, "start": start, "end": start + len(text), "score": score}


# --- workflow spec -----------------------------------------------------------------------------------------------------


def test_without_label_groups_the_spec_has_one_detector_call() -> None:
    model_configs, columns = _spec(Detect(entity_labels=["first_name", "city"]))

    detectors = [c for c in columns if isinstance(c, LLMTextColumnConfig)]
    assert [(c.name, c.model_alias) for c in detectors] == [(COL_RAW_DETECTED, _DETECTOR)]
    assert [c.alias for c in model_configs] == [_DETECTOR, _VALIDATOR, _AUGMENTER]
    assert not any(
        isinstance(c, DetectionTransformConfig) and c.operation == DetectionTransformOperation.COMBINE_GROUP_DETECTIONS
        for c in columns
    )


def test_label_groups_get_one_detector_column_and_alias_each() -> None:
    model_configs, columns = _spec(
        Detect(entity_labels=["first_name", "last_name", "city", "ticket_id"], label_groups=_GROUPS)
    )

    detectors = [c for c in columns if isinstance(c, LLMTextColumnConfig)]
    assert [(c.name, c.model_alias) for c in detectors] == [
        (group_raw_detected_column("person"), group_detector_alias(_DETECTOR, "person")),
        (group_raw_detected_column("geo"), group_detector_alias(_DETECTOR, "geo")),
        (group_raw_detected_column("other"), group_detector_alias(_DETECTOR, "other")),
    ]
    labels = {
        c.alias: (c.inference_parameters.extra_body or {})["labels"]
        for c in model_configs
        if c.alias.startswith(_DETECTOR)
    }
    assert labels[group_detector_alias(_DETECTOR, "person")] == ["first_name", "last_name"]
    assert labels[group_detector_alias(_DETECTOR, "geo")] == ["city"]
    assert labels[group_detector_alias(_DETECTOR, "other")] == ["ticket_id"]
    # The base alias keeps every label (latent detection and exports read it).
    assert sorted(labels[_DETECTOR]) == ["city", "first_name", "last_name", "ticket_id"]

    combine = next(c for c in columns if c.name == COL_RAW_DETECTED)
    assert isinstance(combine, DetectionTransformConfig)
    assert combine.operation == DetectionTransformOperation.COMBINE_GROUP_DETECTIONS
    assert combine.required_columns == [c.name for c in detectors]
    # Exactly one validation column: the union is validated once.
    assert sum(1 for c in columns if c.column_type == "anonymizer-chunked-validation") == 1


def test_group_threshold_matches_detect() -> None:
    model_configs, _ = _spec(Detect(entity_labels=["first_name"], label_groups=_GROUPS, gliner_threshold=0.55))

    person = next(c for c in model_configs if c.alias == group_detector_alias(_DETECTOR, "person"))
    assert (person.inference_parameters.extra_body or {})["threshold"] == 0.55
    assert (person.inference_parameters.extra_body or {})["flat_ner"] is False


def test_regex_constrained_labels_leave_their_groups_and_empty_groups_are_dropped() -> None:
    detect = Detect(
        entity_labels=["first_name", "email"],
        label_groups=[
            DetectionLabelGroup(name="person", labels=["first_name"]),
            DetectionLabelGroup(name="contact", labels=["email"]),
        ],
        regex_rules=[BuiltinRegex(label="email", detect_additional_matches=False)],
    )
    model_configs, columns = _spec(detect)

    detectors = [c for c in columns if isinstance(c, LLMTextColumnConfig)]
    assert [c.model_alias for c in detectors] == [group_detector_alias(_DETECTOR, "person")]
    assert group_detector_alias(_DETECTOR, "contact") not in {c.alias for c in model_configs}


def test_only_regex_constrained_labels_fall_back_to_the_skipped_single_call() -> None:
    detect = Detect(
        entity_labels=["email"],
        label_groups=[DetectionLabelGroup(name="contact", labels=["email"])],
        regex_rules=[BuiltinRegex(label="email", detect_additional_matches=False)],
    )
    _, columns = _spec(detect)

    detectors = [c for c in columns if isinstance(c, LLMTextColumnConfig)]
    assert len(detectors) == 1 and detectors[0].name == COL_RAW_DETECTED and detectors[0].skip is not None


def test_split_spec_survives_config_export_round_trip() -> None:
    _, columns = _spec(Detect(entity_labels=["first_name", "city"], label_groups=_GROUPS))

    combine = next(c for c in columns if c.name == COL_RAW_DETECTED)
    restored = DetectionTransformConfig.model_validate(combine.model_dump(mode="json"))
    assert restored == combine
    assert restored.required_columns == [group_raw_detected_column("person"), group_raw_detected_column("geo")]


# --- fan-in ------------------------------------------------------------------------------------------------------------


def test_combine_concatenates_groups_and_keeps_one_copy_of_an_identical_span() -> None:
    row = {
        "a": json.dumps({"entities": [_entity("Jordan", "first_name", 0, 0.6), _entity("Paris", "city", 20, 0.5)]}),
        "b": json.dumps({"entities": [_entity("Jordan", "First_Name", 0, 0.8), _entity("Jordan", "country", 0, 0.4)]}),
    }

    combined = json.loads(combine_group_detections(row, group_raw_columns=["a", "b"])[COL_RAW_DETECTED])["entities"]

    assert [(e["text"], e["label"], e["score"]) for e in combined] == [
        ("Jordan", "First_Name", 0.8),  # same span and label: the higher score is kept, in first-seen position
        ("Paris", "city", 0.5),
        ("Jordan", "country", 0.4),  # same span, different label: both kept for the validator to decide
    ]


def test_combine_tolerates_empty_and_malformed_group_output() -> None:
    row = {"a": "", "b": "not json", "c": {"entities": [_entity("Ann", "first_name", 3)]}}

    combined = json.loads(combine_group_detections(row, group_raw_columns=["a", "b", "c"])[COL_RAW_DETECTED])

    assert [e["text"] for e in combined["entities"]] == ["Ann"]


# --- end to end through DataDesigner -----------------------------------------------------------------------------------

_TEXT = "Jordan Lee moved to Paris."
_REPLIES = {
    group_detector_alias(_DETECTOR, "person"): {
        "entities": [_entity("Jordan", "first_name", 0), _entity("Lee", "last_name", 7)]
    },
    # "Jordan" also comes back as a country from the geo group: an overlap the validator and reconciliation settle.
    group_detector_alias(_DETECTOR, "geo"): {
        "entities": [_entity("Paris", "city", 20), _entity("Jordan", "country", 0)]
    },
}


class _Client:
    """Detectors answer by alias; the validator keeps every candidate but drops country; the augmenter adds none."""

    def __init__(self, alias: str, log: dict[str, list[ChatCompletionRequest]]) -> None:
        self._alias = alias
        self._log = log

    def _reply(self, request: ChatCompletionRequest) -> str:
        self._log[self._alias].append(request)
        if self._alias in _REPLIES:
            return json.dumps(_REPLIES[self._alias])
        if self._alias == _VALIDATOR:
            prompt = json.dumps(request.messages, default=str)
            entries = re.findall(
                r"'id': '([^']+)', 'conflict_group_id': '[^']*', 'value': '[^']*', 'label': '([^']+)'", prompt
            )
            decisions = [
                {
                    "id": alias,
                    "decision": "drop" if label == "country" else "keep",
                    "proposed_label": None,
                    "reason": "test",
                }
                for alias, label in entries
            ]
            return json.dumps({"decisions": decisions})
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


def test_split_detection_runs_each_group_once_and_validates_the_union_once(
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
        options=Detect(entity_labels=["first_name", "last_name", "city", "country"], label_groups=_GROUPS).resolve(),
        context=detection_context([model(_DETECTOR), model(_VALIDATOR), model(_AUGMENTER)], _SELECTION),
    )

    assert result.failed_records == []
    assert _DETECTOR not in log  # the all-labels alias is not called
    for group, labels in (("person", ["first_name", "last_name"]), ("geo", ["city", "country"])):
        requests = log[group_detector_alias(_DETECTOR, group)]
        assert len(requests) == 1
        assert requests[0].extra_body is not None and requests[0].extra_body["labels"] == labels
    assert len(log[_VALIDATOR]) == 1
    entities = result.dataframe[COL_DETECTED_ENTITIES].iloc[0]["entities"]
    assert sorted((e["value"], e["label"]) for e in entities) == [
        ("Jordan", "first_name"),
        ("Lee", "last_name"),
        ("Paris", "city"),
    ]
    # Each group's raw output stays in the frame, so a benchmark can attribute candidates to groups.
    assert group_raw_detected_column("person") in result.dataframe.columns
