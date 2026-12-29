# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Caller-visible transitions that do not dispatch a graph operation."""

from __future__ import annotations

import inspect
from unittest.mock import patch

import pandas as pd
import pytest

import anonymizer as a
from anonymizer import graph as g
from anonymizer.engine.constants import RECORD_ID_COLUMN
from anonymizer.engine.graph_core.kernel import run_in_frame
from anonymizer.engine.replace.replace_runner import ReplacementResult, ReplacementWorkflow
from anonymizer.interface import anonymizer as facade
from anonymizer.interface.errors import AnonymizerWorkflowError
from anonymizer.interface.results import AnonymizerResult, PreviewResult
from anonymizer.telemetry import TaskStatusEnum


@pytest.mark.parametrize("when", ["before", "detect", "run"])
def test_cancel_legacy_dispatch(when: str) -> None:
    token = g.CancelToken()
    calls = []

    class Detector:
        def run(self, dataframe: pd.DataFrame, **kwargs: object) -> a.DetectorResult:
            calls.append("detect")
            if when == "detect":
                token.cancel()
            return a.DetectorResult(tuple(a.DetectorRow(key) for key in dataframe[RECORD_ID_COLUMN]))

    class Runner(ReplacementWorkflow):
        def run(self, dataframe: pd.DataFrame, **kwargs: object) -> ReplacementResult:
            calls.append("run")
            token.cancel()
            return ReplacementResult(dataframe, [])

    sdk = a.Anonymizer(detection_workflow=Detector(), replace_runner=Runner())
    data = a.TextRecordsInput(records=[a.TextRecord(id="x", text="example")])
    if when == "before":
        token.cancel()
    with pytest.raises(AnonymizerWorkflowError, match="cancelled"):
        run_in_frame(sdk.run, config=a.AnonymizerConfig(replace=a.Redact()), data=data, token=token)
    assert calls == {"before": [], "detect": ["detect"], "run": ["detect", "run"]}[when]


def test_cancel_empty_trace_before_release() -> None:
    token = g.CancelToken()
    token.cancel()
    with pytest.raises(AnonymizerWorkflowError, match="cancelled"):
        run_in_frame(
            a.Anonymizer().preview,
            config=a.AnonymizerConfig(replace=a.Redact()),
            data=a.TraceInput([[" "]]),
            token=token,
        )


def test_preview_constructor_order_and_shallow_projection() -> None:
    full = list(inspect.signature(AnonymizerResult).parameters)
    assert list(inspect.signature(PreviewResult).parameters) == [*full[:4], "preview_num_records", *full[4:]]
    result = AnonymizerResult(
        pd.DataFrame(), pd.DataFrame(), "note", [], a.Hash(key="synthetic"), data_summary="ticket"
    )
    result._shaping_labels = (("name",),)
    preview = facade._as_preview(result, 12, result.replace_method)
    assert preview.preview_num_records == 12
    assert isinstance(preview.replace_method, a.Hash) and preview.replace_method.key is None
    assert preview._shaping_labels == result._shaping_labels
    assert all(getattr(result, name) is getattr(preview, name) for name in full)


def test_reuse_log_and_late_cancellation_leave_session_unmodified() -> None:
    sdk = a.Anonymizer()
    token = g.CancelToken()
    session = g.Session(stable_replacements=True)
    before = session.snapshot().to_bytes()
    stage = a.bind([{"id": 1, "note": "Alice"}], fields=["note"]).detect(
        a.Detect(entity_labels=["first_name"], builtin_regexes=False),
        detector=lambda _: (a.DetectedSpan(0, 5, "first_name", "Alice"),),
    )
    observation = sdk.execute(stage)
    plan = stage.replace(a.Substitute(), proposer=lambda request: {entry.alias: "Maya" for entry in request.entries})
    with (
        patch.object(facade.logger, "info") as info,
        patch.object(sdk, "_maybe_emit_telemetry", side_effect=lambda **_: token.cancel()) as emit,
        pytest.raises(AnonymizerWorkflowError, match="cancelled"),
    ):
        run_in_frame(sdk.execute, plan, observation=observation, session=session, token=token)
    assert emit.call_count == 1
    messages = [str(call.args[0]) for call in info.call_args_list]
    assert session.snapshot().to_bytes() == before
    assert any("Reusing detection observation" in msg for msg in messages)
    assert not any("Running entity detection" in msg for msg in messages)
    assert sdk.execute(plan, observation=observation, session=session).released
    assert session.size == 1


def test_wrapped_cancellation_retains_exception_and_reports_stop() -> None:
    token = g.CancelToken()
    sdk = a.Anonymizer()
    failure = AnonymizerWorkflowError("provider stopped")

    def stop(**kwargs: object) -> None:
        token.cancel()
        raise failure

    with (
        patch.object(sdk, "_run_internal", side_effect=stop),
        patch.object(sdk, "_maybe_emit_telemetry") as emit,
        pytest.raises(AnonymizerWorkflowError) as exc,
    ):
        run_in_frame(
            sdk.run,
            config=a.AnonymizerConfig(replace=a.Redact()),
            data=a.TextRecordsInput(records=[a.TextRecord(id="x", text="example")]),
            token=token,
        )
    assert exc.value is failure
    assert emit.call_args.kwargs["status"] == TaskStatusEnum.CANCELED


@pytest.mark.parametrize("trace", [False, True])
def test_reuse_log_counts_selected_values_inside_one_group(trace: bool) -> None:
    class Detector:
        def run(self, dataframe: pd.DataFrame, **kwargs: object) -> a.DetectorResult:
            return a.DetectorResult(tuple(a.DetectorRow(key) for key in dataframe[RECORD_ID_COLUMN]))

    sdk = a.Anonymizer(detection_workflow=Detector())
    data = (
        a.TraceInput([["left", "right"]])
        if trace
        else a.bind([{"id": 1, "subject": "left", "body": "right"}], fields=["subject", "body"])
    )
    config = a.AnonymizerConfig(replace=a.Redact())
    observed = sdk.observe(data=data, detect=config.detect)
    with patch.object(facade.logger, "info") as info:
        sdk.run(config=config, data=data, observation=observed)
    info.assert_any_call("Reusing detection observation for %d %s", 2, "trace leaves" if trace else "selected fields")
