# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pins the by-value view each writer produces, empty values and labels included, so the shared builder moves no row."""

from __future__ import annotations

import pandas as pd

from anonymizer.engine.constants import COL_ENTITIES_BY_VALUE, COL_FINAL_ENTITIES, COL_TEXT, RECORD_ID_COLUMN
from anonymizer.engine.detection.detect_step import DetectState, detect_step
from anonymizer.engine.detection.detection_workflow import _build_entities_by_value
from anonymizer.engine.detection.result import (
    DetectedSpan,
    DetectionFrame,
    DetectorResult,
    DetectorRow,
    render_detector_result,
)
from anonymizer.engine.graph_core.authoring import GraphScope, ProtectionGraph, Workflow
from anonymizer.engine.graph_core.execution import prepare, protect
from anonymizer.engine.protection_policy import RepeatHandling

TEXT = "Alice Smith met Alice"
NESTED_UNLABELLED = [
    {"value": "Alice Smith", "label": "name", "start_position": 0, "end_position": 11},
    {"value": "Alice", "label": "", "start_position": 0, "end_position": 5},
]


def _detect(repeats: RepeatHandling) -> tuple[str, object]:
    frame = pd.DataFrame({COL_TEXT: [TEXT], RECORD_ID_COLUMN: ["r0"]})

    def detect(df: pd.DataFrame) -> DetectionFrame:
        return DetectionFrame(df.assign(**{COL_FINAL_ENTITIES: [{"entities": NESTED_UNLABELLED}]}), [], (0,))

    scope = GraphScope()
    targets = tuple(scope.datum(t) for t in frame[COL_TEXT])
    state = DetectState()
    result = protect(
        prepare(ProtectionGraph(scope, targets), Workflow("w", (detect_step(frame, detect, state, repeats=repeats),)))
    )
    return result.outcome(targets[0]).terminal, state.detected[0].dataframe[COL_ENTITIES_BY_VALUE][0]


def test_rewrite_row_keeps_the_empty_label_of_a_collapsed_unlabelled_span() -> None:
    """A surviving Rewrite row lists a collapsed unlabelled span's value with the empty label, as it always has."""
    terminal, cell = _detect(RepeatHandling.RELEASE)
    assert terminal == "success"
    assert cell == {
        "entities_by_value": [{"value": "Alice Smith", "labels": ["name"]}, {"value": "Alice", "labels": [""]}]
    }


def test_replace_row_with_the_same_spans_fails_at_detect() -> None:
    terminal, _ = _detect(RepeatHandling.FAIL)
    assert terminal == "failed"


def test_frame_builder_keeps_empty_values_and_labels_sorted_by_value_then_label() -> None:
    cell = {
        "entities": [
            {"value": "b", "label": "y", "start_position": 0, "end_position": 1},
            {"value": "b", "label": "x", "start_position": 2, "end_position": 3},
            {"value": "", "label": "z", "start_position": 4, "end_position": 4},
            {"value": "a", "label": "", "start_position": 5, "end_position": 6},
        ]
    }
    assert _build_entities_by_value(cell) == {
        "entities_by_value": [
            {"value": "", "labels": ["z"]},
            {"value": "a", "labels": [""]},
            {"value": "b", "labels": ["x", "y"]},
        ]
    }


def test_render_skips_empty_labels_and_keeps_the_value() -> None:
    source = pd.DataFrame({COL_TEXT: [TEXT], RECORD_ID_COLUMN: ["r0"]})
    row = DetectorRow("r0", spans=(DetectedSpan(0, 5, "", "Alice"), DetectedSpan(0, 11, "name", "Alice Smith")))
    rendered = render_detector_result(source, DetectorResult(rows=(row,)))
    assert rendered.dataframe[COL_ENTITIES_BY_VALUE][0] == {
        "entities_by_value": [{"value": "Alice", "labels": []}, {"value": "Alice Smith", "labels": ["name"]}]
    }
