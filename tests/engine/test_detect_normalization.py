# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The detect step and the fold of a frame that skipped it normalize the same frame to the same rows."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest

from anonymizer.engine.constants import COL_FINAL_ENTITIES, COL_LATENT_ENTITIES, COL_TEXT, RECORD_ID_COLUMN
from anonymizer.engine.detection import detect_step as step
from anonymizer.engine.detection.result import DetectionFrame
from anonymizer.engine.graph_core.authoring import GraphScope, ProtectionGraph, Workflow
from anonymizer.engine.graph_core.execution import prepare, protect
from anonymizer.engine.protection_policy import RepeatHandling


def _e(text: str, start: int, end: int, label: str) -> dict[str, object]:
    return {"value": text[start:end], "label": label, "start_position": start, "end_position": end}


T = "Alice Smith met Bob at noon in Paris."
LATENT = {
    "latent_entities": [
        {
            "category": "latent_identifier",
            "label": "occupation",
            "value": "baker",
            "confidence": "high",
            "evidence": ["met Bob"],
            "rationale": "The text implies the person works as a baker.",
        }
    ]
}
FRAME = pd.DataFrame(
    {
        COL_TEXT: [T, T, T, "plain", T],
        RECORD_ID_COLUMN: ["nested", "straddling", "malformed", "empty", "latent"],
        COL_FINAL_ENTITIES: [
            {"entities": [_e(T, 0, 5, "first_name"), _e(T, 0, 11, "name")]},
            {"entities": [_e(T, 0, 11, "name"), _e(T, 6, 15, "other")]},
            "not json",
            {"entities": []},
            {"entities": [_e(T, 30, 35, "city")]},
        ],
        COL_LATENT_ENTITIES: [None, {"latent_entities": "bad"}, None, json.dumps(LATENT), LATENT],
    }
)


def _capture(monkeypatch: pytest.MonkeyPatch) -> list[list[step.RowNormalization]]:
    seen: list[list[step.RowNormalization]] = []
    original = step.normalize_rows

    def spy(*args: Any, **kwargs: Any) -> list[step.RowNormalization]:
        seen.append(rows := original(*args, **kwargs))
        return rows

    monkeypatch.setattr(step, "normalize_rows", spy)
    return seen


def test_detect_step_and_fold_normalize_a_frame_to_equal_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _capture(monkeypatch)
    source = FRAME[[COL_TEXT, RECORD_ID_COLUMN]]
    scope = GraphScope()
    targets = tuple(scope.datum(t) for t in source[COL_TEXT])
    state = step.DetectState()
    op = step.detect_step(
        source, lambda df: DetectionFrame(FRAME, [], tuple(range(len(FRAME)))), state, repeats=RepeatHandling.RELEASE
    )
    protect(prepare(ProtectionGraph(scope, targets), Workflow("w", (op,))))
    step.fold_detection_frame(FRAME)
    detected, folded = seen
    assert detected == folded
    assert list(state.detection.rows) == detected
    by_id: dict[str, step.RowNormalization] = {row.record_id: row for row in detected}
    assert by_id["nested"].covered == frozenset({0})
    assert by_id["straddling"].straddling
    assert by_id["malformed"].malformed
    assert [e.label for e in by_id["latent"].latent] == ["occupation"]
    assert [e.label for e in by_id["empty"].latent] == ["occupation"]
    assert by_id["straddling"].latent == ()  # a malformed latent cell has none
