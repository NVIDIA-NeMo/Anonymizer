# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One invocation with detection, including compatibility with callers implementing only run()."""

from __future__ import annotations

from unittest.mock import Mock

import pandas as pd
import pytest

import anonymizer as a
from anonymizer.engine.constants import COL_REPLACED_TEXT, COL_REWRITTEN_TEXT, RECORD_ID_COLUMN
from anonymizer.engine.ndd.failed_record import FailedRecord
from anonymizer.engine.replace.replace_runner import ReplacementResult, ReplacementWorkflow
from anonymizer.engine.rewrite.combined_rewrite_workflow import CombinedRewriteWorkflow
from anonymizer.engine.rewrite.rewrite_workflow import RewriteResult, RewriteWorkflow


@pytest.mark.parametrize("mode", ["replace", "rewrite", "combined"])
@pytest.mark.parametrize("preview", [False, True])
def test_override_keeps_detection_and_runner_failures_separate(mode: str, preview: bool) -> None:
    """A detector omission, an explicit runner failure and a changed ID must each account for one missing row."""
    events: list[str] = []
    step = "replace" if mode == "replace" else "rewrite"
    missing = FailedRecord("b", step, "failed")

    class Detector:
        def run(self, dataframe: pd.DataFrame, **_: object) -> a.DetectorResult:
            events.append("detect")
            assert list(dataframe[RECORD_ID_COLUMN]) == list("abcd")
            return a.DetectorResult(tuple(a.DetectorRow(key) for key in "dcb"))

    def answer(frame: pd.DataFrame, kwargs: dict[str, object]) -> pd.DataFrame:
        assert list(frame[RECORD_ID_COLUMN]) == list("bcd")
        assert kwargs["preview_num_records"] == (4 if preview else None)
        assert not {"binding_graph", "session", "instructions", "rewrite_config", "detect"}.intersection(kwargs)
        frame[RECORD_ID_COLUMN] = ["b", "changed", "d"]
        frame[COL_REPLACED_TEXT if step == "replace" else COL_REWRITTEN_TEXT] = "protected"
        return frame.iloc[:0:-1].reset_index(drop=True)

    class Replace(ReplacementWorkflow):
        def run(self, dataframe: pd.DataFrame, **kwargs: object) -> ReplacementResult:
            events.append("replace")
            return ReplacementResult(answer(dataframe, kwargs), [missing], outcomes=())

    class Rewrite(RewriteWorkflow):
        def run(self, dataframe: pd.DataFrame, **kwargs: object) -> RewriteResult:
            events.append("rewrite")
            return RewriteResult(answer(dataframe, kwargs), [missing], outcomes=())

    class Combined(CombinedRewriteWorkflow):
        def run(self, dataframe: pd.DataFrame, **kwargs: object) -> RewriteResult:
            events.append("combined")
            return RewriteResult(answer(dataframe, kwargs), [missing], outcomes=())

    sdk = a.Anonymizer(
        detection_workflow=Detector(),
        replace_runner=Replace(),
        rewrite_runner=Rewrite(Mock()),
        combined_rewrite_runner=Combined(Mock()),
    )
    data = a.TextRecordsInput(records=[a.TextRecord(id=k, text=k) for k in "abcd"])
    config = (
        a.AnonymizerConfig(replace=a.Redact())
        if mode == "replace"
        else a.AnonymizerConfig(rewrite=a.Rewrite(use_combined_graph=mode == "combined"))
    )
    result = sdk.preview(config=config, data=data, num_records=8) if preview else sdk.run(config=config, data=data)
    assert events == ["detect", mode]
    assert list(result.trace_dataframe[RECORD_ID_COLUMN]) == ["d"]
    assert result.failed_records == [
        FailedRecord("a", "detect", "dropped_output"),
        missing,
        FailedRecord("c", step, "unplaced_output"),
    ]
    with pytest.raises(IndexError, match="no protection outcomes"):
        result.outcome(0)
