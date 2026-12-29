# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The observation stores detector answers before normalization and owns every mutable cell."""

from __future__ import annotations

import pickle
from dataclasses import FrozenInstanceError, replace
from unittest.mock import Mock

import pandas as pd
import pytest

from anonymizer import (
    Anonymizer,
    AnonymizerConfig,
    Detect,
    DetectedSpan,
    DetectorResult,
    DetectorRow,
    FailedRecord,
    InvalidConfigError,
    Redact,
    RegexRule,
)
from anonymizer.config.options import RunContext
from anonymizer.engine.constants import (
    COL_AUGMENTED_ENTITIES,
    COL_ENTITIES_BY_VALUE,
    COL_FINAL_ENTITIES,
    COL_TEXT,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.result import render_detector_result
from anonymizer.interface.binding import bind
from anonymizer.interface.observation import create_observation, reuse_observation, validate_observation
from anonymizer.interface.trace_records import TraceInput
from anonymizer.interface.trace_records import bind as bind_trace


def test_ordered_inspection_retains_an_isolated_uncollapsed_response() -> None:
    data = bind([{"id": i, "body": "Dana Lee"} for i in range(6)], fields=["body"])
    frame = pd.DataFrame({COL_TEXT: ["Dana Lee"] * 6, RECORD_ID_COLUMN: list("012345")})
    name = DetectedSpan(0, 8, "full_name", "Dana Lee")
    inner = DetectedSpan(0, 4, "first_name", "Dana")
    failure = FailedRecord("1", "detect", "dropped_output")
    response = DetectorResult(
        (
            DetectorRow("5", (replace(name, end=30),)),
            DetectorRow("4"),
            DetectorRow("2"),
            DetectorRow("0", (inner, name), (("Other", "label"),)),
        ),
        (failure,),
    )
    rendered = render_detector_result(frame, response)
    unknown = {"entities": [{"value": "Absent", "label": "first_name", "placement": "unlocated"}], "items": 1}
    rendered.dataframe[COL_AUGMENTED_ENTITIES] = [None, None, unknown, None]
    detection = Mock(return_value=rendered)
    config = Detect()
    workflow = object()
    observation = create_observation(data, config, None, workflow, frame, detection)
    assert [f.status for f in observation.fields] == [
        "answered",
        "failed",
        "answered_empty",
        "omitted",
        "incomplete",
        "failed",
    ]
    assert [f.coverage for f in observation.fields] == [
        "complete",
        "missing",
        "complete",
        "missing",
        "incomplete",
        "missing",
    ]
    first = observation.field(0, "body")
    assert first.mentions[0].datum is data.datum(0, "body")
    assert [m.text for m in first.mentions] == ["Dana Lee"]
    assert not first.origins(first.mentions[0])
    assert observation.field(1, "body").failure == failure
    assert observation.field(3, "body").failure == replace(failure, record_id="3")
    assert observation.field(4, "body").unlocated_count == 1
    assert observation.field(5, "body").reason == "mention_out_of_range"
    assert "Dana" not in repr(observation) + repr(first)
    with pytest.raises(FrozenInstanceError):
        setattr(first, "reason", "edited")
    with pytest.raises(ValueError):
        replace(observation, fields=())
    with pytest.raises(TypeError):
        pickle.dumps(observation)

    def read() -> None:
        result = reuse_observation(observation, data, config, None, workflow, frame)
        assert result.source_positions == (0, 2, 4, 5)
        assert [f.record_id for f in result.failed_records] == ["1", "3"]
        assert result.omitted_ids == {"3"}
        assert [e["value"] for e in result.dataframe.at[0, COL_FINAL_ENTITIES]["entities"]] == ["Dana", "Dana Lee"]
        assert result.dataframe.at[2, COL_AUGMENTED_ENTITIES]["entities"][0]["value"] == "Absent"
        assert result.dataframe.at[0, COL_ENTITIES_BY_VALUE]["entities_by_value"][-1]["value"] == "Other"
        result.dataframe.at[0, COL_FINAL_ENTITIES]["entities"].clear()
        result.dataframe.at[0, COL_ENTITIES_BY_VALUE]["entities_by_value"].clear()
        result.dataframe.at[2, COL_AUGMENTED_ENTITIES]["entities"].clear()
        assert result.failed_records[0].reason == "dropped_output"
        object.__setattr__(result.failed_records[0], "reason", "edited")
        result.failed_records.clear()

    object.__setattr__(failure, "reason", "edited")
    object.__setattr__(observation.field(1, "body").failure, "reason", "edited")
    rendered.failed_records.clear()
    rendered.dataframe.at[0, COL_FINAL_ENTITIES]["entities"].clear()
    rendered.dataframe.at[2, COL_AUGMENTED_ENTITIES]["entities"].clear()
    read()
    read()
    with pytest.raises(InvalidConfigError):
        reuse_observation(observation, data, config, None, workflow, frame.iloc[::-1])
    detection.assert_called_once()


class _Validator:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, _: object) -> bool:
        self.calls += 1
        return True

    def __deepcopy__(self, memo: object) -> None:
        raise AssertionError("A declared validator is an in-process dependency.")

    def __eq__(self, other: object) -> bool:
        raise AssertionError("Comparing validator objects may have side effects.")


def test_policy_snapshot_preserves_validator_identity_and_freezes_nested_settings() -> None:
    data = bind([{"id": "one", "ticket": "tag"}], fields=["ticket"])
    frame = pd.DataFrame({COL_TEXT: ["tag"], RECORD_ID_COLUMN: ["0"]})
    validator = _Validator()
    rule = RegexRule(label="ticket_id", pattern="tag", validator=validator)
    config = Detect(entity_labels=["ticket_id"], regex_rules=[rule], entity_label_examples={"ticket_id": ["tag"]})
    workflow = object()
    response = render_detector_result(frame, DetectorResult((DetectorRow("0"),)))
    observation = create_observation(data, config, None, workflow, frame, lambda _: response)
    validate_observation(observation, data, data.detect(config).config, None, workflow)
    validate_observation(observation, data, TraceInput([]).detect(config).config, None, workflow)
    assert validator.calls == 0
    validator(object())
    validate_observation(observation, data, config, None, workflow)
    assert validator.calls == 1
    alternate = rule.model_copy(update={"validator": _Validator()})
    changed = config.validator.model_copy(update={"max_entities_per_call": 12})
    for patch in ({"regex_rules": [alternate]}, {"validator": changed}):
        with pytest.raises(InvalidConfigError):
            validate_observation(observation, data, config.model_copy(update=patch), None, workflow)
    config.entity_label_examples["ticket_id"].append("later")
    with pytest.raises(InvalidConfigError):
        validate_observation(observation, data, config, None, workflow)


def test_trace_blanks_keep_original_leaf_coordinates_and_do_not_require_a_detector() -> None:
    data = TraceInput([["  ", "secret"]], {(0, (1,)): "drop"})
    config = Detect()
    workflow = object()
    observation = create_observation(data, config, None, workflow, None, None, binding=bind_trace(data))
    assert observation.leaf(0, (0,)).status == "blank"
    with pytest.raises(KeyError):
        observation.leaf(0, (1,))
    with pytest.raises(KeyError):
        observation.leaf(0, (False,))
    validate_observation(observation, data.detect(config).data, config, None, workflow)
    data.traces.append([])
    with pytest.raises(InvalidConfigError):
        validate_observation(observation, data, config, None, workflow)


def test_source_uses_graph_order_and_checks_both_typed_field_indexes() -> None:
    data = bind([{"id": 1, "a": "same", "b": "same"}], fields=["a", "b"])
    frame = pd.DataFrame({COL_TEXT: ["same", "same"], RECORD_ID_COLUMN: ["0", "1"]})
    config = Detect()
    workflow = object()
    answer = render_detector_result(frame, DetectorResult((DetectorRow("0"), DetectorRow("1"))))
    shuffled = replace(data, sources=dict(reversed(tuple(data.sources.items()))))
    observation = create_observation(shuffled, config, None, workflow, frame, lambda _: answer)
    assert observation.fields == (observation.field(1, "a"), observation.field(1, "b"))
    validate_observation(observation, data, config, None, workflow)
    a, b = data.graph.targets
    swapped = replace(data, _targets={data.sources[a]: b, data.sources[b]: a})
    with pytest.raises(InvalidConfigError):
        validate_observation(observation, swapped, config, None, workflow)
    for key in (True, 1.0):
        bad = replace(data.sources[a], row_id=key)
        with pytest.raises(InvalidConfigError):
            validate_observation(
                observation, replace(data, sources={a: bad, b: data.sources[b]}), config, None, workflow
            )
    object.__setattr__(data.sources[a], "row_id", 2)
    assert observation.field(1, "a") is observation.fields[0]
    with pytest.raises(InvalidConfigError):
        validate_observation(observation, data, config, None, workflow)


def test_explicit_trace_replay_compares_original_scalars_without_surrogate_aliasing() -> None:
    data = TraceInput([["  ", "\U0001f552"]], {(0, (1,)): "preserve"})
    config = Detect()
    workflow = object()
    observation = create_observation(data, config, None, workflow, None, None, binding=bind_trace(data))
    data.traces[0] = ["  ", "\ud83d\udd52"]
    with pytest.raises(InvalidConfigError):
        validate_observation(observation, data, config, None, workflow)


class _SelectionAwareDetector:
    def __init__(self) -> None:
        self.calls = 0

    def run(self, dataframe: pd.DataFrame, *, context: RunContext, **_: object) -> DetectorResult:
        self.calls += 1
        mark = context.models.replace.replacement_generator == "changed"
        spans = (DetectedSpan(0, 4, "first_name", "Dana"),) if mark else ()
        return DetectorResult((DetectorRow(dataframe[RECORD_ID_COLUMN].iat[0], spans),))


def test_custom_workflow_can_use_a_non_detection_selector_to_decide_what_is_sensitive() -> None:
    detector = _SelectionAwareDetector()
    sdk = Anonymizer(detection_workflow=detector)
    data = bind([{"id": "one", "body": "Dana"}], fields=["body"])
    frame = pd.DataFrame({COL_TEXT: ["Dana"], RECORD_ID_COLUMN: ["0"]})
    config = AnonymizerConfig(detect=Detect(entity_labels=["first_name"]), replace=Redact())
    context = sdk._run_context(data_summary=None, preview_num_records=None)
    detect = sdk._detector(config.detect.resolve(), context, None, None)
    observation = create_observation(data, config.detect, None, detector, frame, detect, context=context)
    assert observation.field("one", "body").status == "answered_empty"
    assert sdk.run(data=data, config=config).released["one"]["body"] == "Dana"
    context.models.replace.replacement_generator = "changed"
    assert "Dana" not in sdk.run(data=data, config=config).released["one"]["body"]
    with pytest.raises(InvalidConfigError):
        validate_observation(observation, data, config.detect, None, detector, context=context)
    assert detector.calls == 3


def test_stock_detection_is_independent_of_replacement_selection() -> None:
    sdk = Anonymizer()
    workflow = sdk._detection_workflow
    context = sdk._run_context(data_summary=None, preview_num_records=None)
    data = bind([{"id": "one", "body": "Dana"}], fields=["body"])
    frame = pd.DataFrame({COL_TEXT: ["Dana"], RECORD_ID_COLUMN: ["0"]})
    response = render_detector_result(frame, DetectorResult((DetectorRow("0"),)))
    config = Detect()
    observation = create_observation(data, config, None, workflow, frame, lambda _: response, context=context)
    context.models.replace.replacement_generator = "changed"
    validate_observation(observation, data, config, None, workflow, context=context)
