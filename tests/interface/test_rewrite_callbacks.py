# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ordinary inputs must honor local Rewrite rules, including passthrough rows."""

from __future__ import annotations

import logging
from unittest.mock import Mock

import pandas as pd
import pytest

import anonymizer as a
from anonymizer.config.options import DetectionOptions
from anonymizer.engine.constants import RECORD_ID_COLUMN

_ADDRESS = "a@example.test"


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("preview", [False, True])
@pytest.mark.parametrize("mode", ["pass", "fail", "excluded", "override"])
def test_preservation_rule_on_ordinary_input(
    combined: bool, preview: bool, mode: str, caplog: pytest.LogCaptureFixture
) -> None:
    reads = []
    seen = []

    class Detector:
        def run(self, dataframe: pd.DataFrame, *, options: DetectionOptions, **_: object) -> a.DetectorResult:
            reads.append(options.ordered_labels)
            (identifier,) = dataframe[RECORD_ID_COLUMN]
            return a.DetectorResult(
                (a.DetectorRow(identifier, (a.DetectedSpan(0, len(_ADDRESS), "email", _ADDRESS),)),)
            )

    def judge(view: a.RewriteReview) -> a.RewriteFinding:
        seen.append(view)
        return view.finding(mode == "pass")

    sdk = a.Anonymizer(detection_workflow=Detector())
    if mode == "override":
        runner = sdk._combined_rewrite_runner if combined else sdk._rewrite_runner
        runner.run_with_detection = Mock(side_effect=AssertionError)
    config = a.AnonymizerConfig(
        detect=a.Detect(entity_labels=["first_name"], excluded_entity_labels=["email"] if mode == "excluded" else None),
        rewrite=a.Rewrite(evaluator=judge, preserve=("email",), use_combined_graph=combined),
    )
    data = a.TextRecordsInput(records=[a.TextRecord(id="r", text=_ADDRESS)])
    run = sdk.preview if preview else sdk.run
    if mode in {"excluded", "override"}:
        with pytest.raises(a.InvalidConfigError):
            sdk.validate_config(config)
        with pytest.raises(a.InvalidConfigError):
            run(config=config, data=data)
        assert not reads and not seen
        return
    with caplog.at_level(logging.INFO, logger="anonymizer"):
        result = run(config=config, data=data)
    assert "effective detection scope: 2 labels (configured: 1, removed by exclusions: 0)" in caplog.text
    assert result.outcome(0).protected is (mode == "pass")
    assert reads == [("email", "first_name")]
    (view,) = seen
    assert view.source == view.candidate == _ADDRESS and not view.selected
    assert view.preserved == (a.graph.Span(0, len(_ADDRESS)),)
