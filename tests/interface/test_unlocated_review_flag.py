# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The facade flags a record whose augmenter value could not be located, whatever the rewrite runner returns."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import pandas as pd
import pytest

from anonymizer.config.anonymizer_config import AnonymizerConfig, Rewrite, TextRecord, TextRecordsInput
from anonymizer.engine.constants import (
    COL_AUGMENTED_ENTITIES,
    COL_FINAL_ENTITIES,
    COL_NEEDS_HUMAN_REVIEW,
    COL_REWRITTEN_TEXT,
    COL_TEXT,
)
from anonymizer.engine.detection.detection_workflow import EntityDetectionWorkflow
from anonymizer.engine.detection.result import DetectionFrame, DetectorResult
from anonymizer.engine.rewrite.rewrite_workflow import RewriteResult, RewriteWorkflow
from anonymizer.interface.anonymizer import Anonymizer
from tests.detector_results import as_detector_result

_UNLOCATED = {"entities": [{"value": "Zed", "label": "first_name", "placement": "unlocated"}], "items": 1}
_TEXTS = {"flagged": "Alice works at Acme", "plain": "Alice lives in Oslo"}


class _Detector:
    """Detects ``Alice`` in every row; the ``flagged`` row's augmenter proposed a value not in its text."""

    def __init__(self, augmented: dict[str, object]) -> None:
        self._augmented = augmented

    def run(self, dataframe: pd.DataFrame, **_: object) -> DetectorResult:
        entities = [{"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5}]
        frame = dataframe.assign(**{COL_FINAL_ENTITIES: [{"entities": entities}] * len(dataframe)})
        found = as_detector_result(dataframe, DetectionFrame(frame, [], tuple(range(len(frame)))))
        cells = [self._augmented.get(text) for text in dataframe[COL_TEXT]]
        object.__setattr__(found, "_diagnostics", dataframe.assign(**{COL_AUGMENTED_ENTITIES: cells}))
        return found


def _answer(frame: pd.DataFrame, review: bool) -> pd.DataFrame:
    """The runner's own output: the text rewritten and, when ``review``, a review flag of False on every row."""
    answered = frame.assign(**{COL_REWRITTEN_TEXT: [f"R<{t}>" for t in frame[COL_TEXT]]})
    return answered.assign(**{COL_NEEDS_HUMAN_REVIEW: False}) if review else answered


class _RunOverride(RewriteWorkflow):
    """Overrides ``run()`` without forwarding to the built-in one."""

    def __init__(self, review: bool = True) -> None:
        super().__init__(adapter=Mock())
        self._review = review

    def run(self, dataframe: pd.DataFrame, **_: Any) -> RewriteResult:  # type: ignore[override]
        return RewriteResult(dataframe=_answer(dataframe, self._review), failed_records=[])


class _RunWithDetectionOverride(RewriteWorkflow):
    """Overrides ``run_with_detection()`` without forwarding: it detects, then answers every row itself."""

    def __init__(self, review: bool = True) -> None:
        super().__init__(adapter=Mock())
        self._review = review

    def run_with_detection(self, dataframe: pd.DataFrame, *, detect: Any, **_: Any) -> RewriteResult:
        detection = detect(dataframe)
        return RewriteResult(
            dataframe=_answer(detection.dataframe, self._review),
            failed_records=list(detection.failed_records),
            detection=detection,
        )


_Runner = type[_RunOverride] | type[_RunWithDetectionOverride]


def _run(runner: RewriteWorkflow, tmp_path: Path, augmented: dict[str, object]) -> pd.DataFrame:
    anonymizer = Anonymizer(
        artifact_path=tmp_path,
        detection_workflow=cast(EntityDetectionWorkflow, _Detector(augmented)),
        rewrite_runner=runner,
    )
    data = TextRecordsInput(records=[TextRecord(id=i, text=t) for i, t in _TEXTS.items()])
    result = anonymizer.run(config=AnonymizerConfig(rewrite=Rewrite(), emit_telemetry=False), data=data)
    assert result.failed_records == []
    return result.dataframe


@pytest.mark.parametrize("runner", [_RunOverride, _RunWithDetectionOverride], ids=["run", "run_with_detection"])
def test_a_custom_runner_that_does_not_forward_still_flags_an_unlocated_value(runner: _Runner, tmp_path: Path) -> None:
    out = _run(runner(), tmp_path, {_TEXTS["flagged"]: _UNLOCATED})
    assert list(out["text_rewritten"]) == [f"R<{t}>" for t in _TEXTS.values()]
    assert out[COL_NEEDS_HUMAN_REVIEW].tolist() == [True, False]


@pytest.mark.parametrize("runner", [_RunOverride, _RunWithDetectionOverride], ids=["run", "run_with_detection"])
def test_the_review_column_is_added_only_when_a_row_is_flagged(runner: _Runner, tmp_path: Path) -> None:
    flagged = _run(runner(review=False), tmp_path, {_TEXTS["flagged"]: _UNLOCATED})
    plain = _run(runner(review=False), tmp_path, {})
    assert flagged[COL_NEEDS_HUMAN_REVIEW].tolist() == [True, False]
    assert COL_NEEDS_HUMAN_REVIEW not in plain.columns
