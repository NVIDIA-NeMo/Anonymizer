# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Protection summaries count published groups separately from physical inputs."""

from __future__ import annotations

import logging
from unittest.mock import patch

import pandas as pd
import pytest

import anonymizer as a
from anonymizer import graph as g
from anonymizer.engine.constants import RECORD_ID_COLUMN
from anonymizer.interface.trace_records import Binding


def _completed(log: pytest.LogCaptureFixture) -> list[str]:
    return [line.split(" — ")[-1] for line in log.messages if "Pipeline complete" in line]


class _Detector:
    def run(self, dataframe: pd.DataFrame, **kwargs: object) -> a.DetectorResult:
        return a.DetectorResult(tuple(a.DetectorRow(key) for key in dataframe[RECORD_ID_COLUMN]))


def _tickets() -> a.BoundInput:
    return a.bind(
        [
            {"id": 1, "seq": 1, "ticket": 1, "title": "same", "message": "same"},
            {"id": 2, "seq": 2, "ticket": 1, "title": "same", "message": "review"},
            {"id": 3, "seq": 3, "ticket": 2, "title": "same", "message": "same"},
        ],
        fields=["title", "message"],
        group_by="ticket",
        order_by="seq",
    )


@pytest.mark.parametrize("reuse", [True, False])
def test_summary_uses_group_identity_and_final_release(reuse: bool, caplog: pytest.LogCaptureFixture) -> None:
    def gate(text: str, assess: g.Assessor) -> g.Assessment:
        return assess(text != "review")

    sdk = a.Anonymizer(detection_workflow=_Detector())
    source = _tickets()
    stage = source.detect(a.Detect())
    plan = sdk.stock(stage.replace(a.Redact())).verify(
        g.Operation.verifier("review", gate, checks=("approved",), subject=(g.TEXT,))
    )
    with caplog.at_level(logging.INFO, logger="anonymizer"):
        observed = sdk.execute(stage) if reuse else None
        sdk.execute(stage.assess(lambda _: True), observation=observed)
        assert not _completed(caplog)
        result = sdk.execute(plan, observation=observed)
        assert set(result.released) == {3}
        dependent = plan.depend(g.Dependency(source.datum(3, "title"), source.datum(1, "title")))
        assert not sdk.execute(dependent, observation=observed).released
    assert _completed(caplog) == [
        "6 selected fields processed, 0 processing failures, 2 Records (1 released, 1 withheld)",
        "6 selected fields processed, 0 processing failures, 2 Records (0 released, 2 withheld)",
    ]
    assert "6 records" not in caplog.text
    assert "Loaded 6 in-memory rows" in caplog.text
    assert "in-memory records" not in caplog.text


def test_preview_counts_only_selected_whole_records(caplog: pytest.LogCaptureFixture) -> None:
    sdk = a.Anonymizer(detection_workflow=_Detector())
    with caplog.at_level(logging.INFO, logger="anonymizer"):
        result = sdk.preview(config=a.AnonymizerConfig(replace=a.Redact()), data=_tickets(), num_records=1)
    assert set(result.released) == {1, 2}
    assert _completed(caplog) == [
        "4 selected fields processed, 0 processing failures, 1 Record (1 released, 0 withheld)"
    ]


def test_trace_counts_nonblank_work_and_all_outputs(caplog: pytest.LogCaptureFixture) -> None:
    sdk = a.Anonymizer(detection_workflow=_Detector())
    config = a.AnonymizerConfig(replace=a.Redact())
    with caplog.at_level(logging.INFO, logger="anonymizer"):
        sdk.run(config=config, data=a.TraceInput([[" ", "body"], [""]]))
        sdk.run(config=config, data=a.TraceInput([[" ", ""]]))
    assert _completed(caplog) == [
        "1 trace leaf processed, 0 processing failures, 2 traces (2 released, 0 withheld)",
        "0 trace leaves processed, 0 processing failures, 1 trace (1 released, 0 withheld)",
    ]


@pytest.mark.parametrize("during", ["projection", "telemetry"])
def test_no_completion_when_submission_raises(during: str, caplog: pytest.LogCaptureFixture) -> None:
    sdk = a.Anonymizer(detection_workflow=_Detector())
    target, method = (Binding, "finish") if during == "projection" else (sdk, "_maybe_emit_telemetry")
    with (
        caplog.at_level(logging.INFO, logger="anonymizer"),
        patch.object(target, method, side_effect=RuntimeError),
        pytest.raises(RuntimeError),
    ):
        sdk.run(config=a.AnonymizerConfig(replace=a.Redact()), data=a.TraceInput([["value"]]))
    assert not _completed(caplog)
