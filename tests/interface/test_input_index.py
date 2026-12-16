# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest

from anonymizer.config.anonymizer_config import AnonymizerConfig, AnonymizerInput, EvaluateConfig, Rewrite
from anonymizer.config.replace_strategies import Redact, Substitute
from anonymizer.engine.constants import COL_ENTITIES_BY_VALUE, COL_FINAL_ENTITIES, COL_REPLACEMENT_MAP, RECORD_ID_COLUMN
from anonymizer.engine.detection.detection_workflow import EntityDetectionWorkflow
from anonymizer.engine.detection.result import DetectionFrame, _build_entities_by_value
from anonymizer.engine.ndd.adapter import FailedRecord, NddAdapter, WorkflowRunResult
from anonymizer.interface.anonymizer import Anonymizer
from tests.detector_results import builtin_stub
from tests.engine.slot_answers import by_id

TEXTS = ["Alice wrote one.", "Alice wrote two.", "Alice wrote three."]
CONFIGS = {
    "redact": (AnonymizerConfig(replace=Redact()), True),
    "substitute": (AnonymizerConfig(replace=Substitute()), True),
    "rewrite": (AnonymizerConfig(rewrite=Rewrite()), False),  # no entities: no rewrite model calls
}
INDEXES = {
    "named": pd.Index(["r1", "r2", "r3"], name="rid"),
    "filtered": pd.Index([0, 2, 3]),
    "repeated": pd.Index(["x", "x", "y"], name="k"),
}


def _detector(*, entities: bool, fail_middle: bool) -> EntityDetectionWorkflow:
    """The built-in detector with its pipeline (``detect_frame``) returning a fresh 0..n-1 index, as DataDesigner's
    output does; the built-in ``run`` turns it into the ``DetectorResult`` every detector returns."""

    def detect(frame: pd.DataFrame, **_: object) -> DetectionFrame:
        positions = [0, 2] if fail_middle else [0, 1, 2]
        failed = [FailedRecord(str(frame[RECORD_ID_COLUMN].iloc[1]), "detect", "test")] if fail_middle else []
        out = frame.iloc[positions].copy()
        spans = [{"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5}] if entities else []
        out[COL_FINAL_ENTITIES] = [{"entities": spans} for _ in positions]
        out[COL_ENTITIES_BY_VALUE] = [_build_entities_by_value({"entities": spans}) for _ in positions]
        out = out.reset_index(drop=True)
        return DetectionFrame(dataframe=out, failed_records=failed, source_positions=tuple(positions))

    return builtin_stub(detect)


def _fake_run_workflow(self: NddAdapter, df: pd.DataFrame, **_: Any) -> WorkflowRunResult:
    out = df.copy().reset_index(drop=True)
    out[COL_REPLACEMENT_MAP] = [
        {"replacements": [{"original": "Alice", "label": "first_name", "synthetic": "Carol"}]}
    ] * len(out)
    return WorkflowRunResult(dataframe=by_id(out), failed_records=[], source_positions=tuple(range(len(out))))


def _input(tmp_path: Path, index: pd.Index | None) -> AnonymizerInput:
    frame = pd.DataFrame({"text": TEXTS})
    if index is None:
        path = tmp_path / "plain.csv"
        frame.to_csv(path, index=False)
    else:
        frame.index = index
        path = tmp_path / "data.parquet"
        frame.to_parquet(path)
    return AnonymizerInput(source=str(path), text_column="text")


@pytest.mark.parametrize("config_name", list(CONFIGS))
@pytest.mark.parametrize("call", ["run", "preview"])
@pytest.mark.parametrize("index_name", [*INDEXES, "csv"])
@pytest.mark.parametrize("fail_middle", [False, True], ids=["all", "middle_failed"])
def test_results_keep_the_input_index(
    tmp_path: Path, config_name: str, call: str, index_name: str, fail_middle: bool
) -> None:
    config, entities = CONFIGS[config_name]
    index = INDEXES.get(index_name)
    expected = pd.RangeIndex(3) if index is None else index
    if fail_middle:
        expected = expected[[0, 2]]
    anonymizer = Anonymizer(detection_workflow=_detector(entities=entities, fail_middle=fail_middle))
    data = _input(tmp_path, index)
    with patch.object(NddAdapter, "run_workflow", _fake_run_workflow):
        result = (
            anonymizer.run(config=config, data=data)
            if call == "run"
            else anonymizer.preview(config=config, data=data, num_records=3)
        )
        evaluated = anonymizer.evaluate(result) if call == "run" else None

    for frame in (
        result.dataframe,
        result.trace_dataframe,
        *((evaluated.dataframe, evaluated.trace_dataframe) if evaluated else ()),
    ):
        assert list(frame.index) == list(expected)
        assert frame.index.name == expected.name


@pytest.mark.parametrize(
    ("config", "evaluate_config"),
    [
        (AnonymizerConfig(replace=Substitute()), None),
        (AnonymizerConfig(replace=Redact()), EvaluateConfig(compute_detection_validity=True)),
    ],
    ids=["substitute", "redact_detection_validity"],
)
def test_evaluate_with_repeated_labels_degrades_when_judges_fail(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, config: AnonymizerConfig, evaluate_config: EvaluateConfig | None
) -> None:
    anonymizer = Anonymizer(detection_workflow=_detector(entities=True, fail_middle=False))
    with patch.object(NddAdapter, "run_workflow", _fake_run_workflow):
        result = anonymizer.run(config=config, data=_input(tmp_path, INDEXES["repeated"]))

    def unavailable(self: NddAdapter, df: pd.DataFrame, **_: Any) -> WorkflowRunResult:
        raise RuntimeError("endpoint down")

    with patch.object(NddAdapter, "run_workflow", unavailable), caplog.at_level(logging.WARNING):
        evaluated = anonymizer.evaluate(result, config=evaluate_config)

    assert "unavailable" in caplog.text
    assert list(evaluated.dataframe.index) == ["x", "x", "y"]
    assert evaluated.dataframe.index.name == "k"
