# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
from unittest.mock import Mock

import pandas as pd
import pytest

from anonymizer.config import options as config_options
from anonymizer.config.anonymizer_config import AnonymizerConfig, TextRecord, TextRecordsInput
from anonymizer.config.models import ModelSelection
from anonymizer.config.replace_strategies import Redact
from anonymizer.config.rewrite import PrivacyGoal
from anonymizer.engine.constants import COL_TEXT, RECORD_ID_COLUMN
from anonymizer.engine.detection import result as detection_result
from anonymizer.engine.detection.detection_workflow import EntityDetectionWorkflow
from anonymizer.engine.ndd.model_loader import load_default_model_selection
from anonymizer.interface import workflows
from anonymizer.interface.anonymizer import Anonymizer
from anonymizer.interface.workflows import (
    DetectedSpan,
    DetectionOptions,
    DetectionWorkflow,
    DetectorResult,
    DetectorRow,
    RunContext,
)


class _Conforming:
    def run(
        self,
        dataframe: pd.DataFrame,
        *,
        options: DetectionOptions,
        context: RunContext,
        latent_goal: PrivacyGoal | None = None,
    ) -> DetectorResult:
        """Answers every record with a span over its first five characters."""
        return DetectorResult(
            rows=tuple(
                DetectorRow(
                    record_id=str(record_id), spans=(DetectedSpan(start=0, end=5, label="first_name", value=text[:5]),)
                )
                for record_id, text in zip(dataframe[RECORD_ID_COLUMN], dataframe[COL_TEXT])
            )
        )


class _KeywordListDetector:
    def run(self, dataframe: pd.DataFrame, *, gliner_detection_threshold: float) -> DetectorResult:
        return DetectorResult()


class _NoLatentDefault:
    def run(
        self,
        dataframe: pd.DataFrame,
        *,
        options: DetectionOptions,
        context: RunContext,
        latent_goal: PrivacyGoal | None,
    ) -> DetectorResult:
        return DetectorResult()


class _Swallowing:
    def run(self, dataframe: pd.DataFrame, **_: object) -> DetectorResult:
        return DetectorResult()


# Static pins, checked by the type checker: a conforming class, a `**_` class and a Mock satisfy the Protocol; a
# keyword-list workflow, one without the `latent_goal` default and the built-in workflow (it returns a frame, accepted
# from that class alone) do not.
_builtin: DetectionWorkflow = EntityDetectionWorkflow(adapter=Mock())  # ty: ignore[invalid-assignment]
_conforming: DetectionWorkflow = _Conforming()
_swallowing: DetectionWorkflow = _Swallowing()
_mock: DetectionWorkflow = Mock()
_legacy: DetectionWorkflow = _KeywordListDetector()  # ty: ignore[invalid-assignment]
_no_default: DetectionWorkflow = _NoLatentDefault()  # ty: ignore[invalid-assignment]


def _context() -> RunContext:
    return RunContext(model_configs=(), models=load_default_model_selection())


def test_run_context_has_exactly_four_fields() -> None:
    assert [field.name for field in dataclasses.fields(RunContext)] == [
        "model_configs",
        "models",
        "data_summary",
        "preview_num_records",
    ]


def test_run_context_is_frozen() -> None:
    context = _context()
    with pytest.raises(dataclasses.FrozenInstanceError):
        context.data_summary = "changed"  # ty: ignore[invalid-assignment]
    assert isinstance(context.models, ModelSelection)


def test_workflows_module_reexports_the_types_a_workflow_needs() -> None:
    assert workflows.DetectionOptions is config_options.DetectionOptions
    assert workflows.RunContext is config_options.RunContext
    assert workflows.DetectorResult is detection_result.DetectorResult
    assert workflows.DetectorRow is detection_result.DetectorRow
    assert workflows.DetectedSpan is detection_result.DetectedSpan
    assert not hasattr(workflows, "EntityDetectionResult")


def test_a_workflow_written_to_the_protocol_runs() -> None:
    data = TextRecordsInput(records=[TextRecord(id="r1", text="Alice met Bob")])
    result = Anonymizer(detection_workflow=_Conforming()).run(config=AnonymizerConfig(replace=Redact()), data=data)
    assert result.failed_records == []
    assert result.dataframe["text_replaced"].tolist() == ["[REDACTED_FIRST_NAME] met Bob"]
