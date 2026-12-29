# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import concurrent.futures
from dataclasses import replace
from typing import Any, Literal
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from anonymizer.config.anonymizer_config import AnonymizerConfig
from anonymizer.config.replace_strategies import Annotate, Redact, Substitute
from anonymizer.engine.constants import (
    COL_ENTITIES_BY_VALUE,
    COL_FINAL_ENTITIES,
    COL_SLOTS_FOR_REPLACE,
    COL_TEXT,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.result import DetectionFrame, _build_entities_by_value
from anonymizer.engine.graph_core.session import Session, SessionSnapshot
from anonymizer.engine.replace.replace_runner import ReplacementWorkflow
from anonymizer.interface.anonymizer import Anonymizer
from anonymizer.interface.errors import InvalidConfigError
from anonymizer.interface.results import AnonymizerResult
from anonymizer.interface.trace_records import Binding, TraceInput, bind
from anonymizer.interface.workflows import DetectedSpan, DetectorResult, DetectorRow
from anonymizer.telemetry import TaskEnum, TaskStatusEnum
from tests.detector_results import builtin_stub
from tests.engine.slot_answers import SlotAnswers


def _alice(frame: pd.DataFrame, **_: object) -> DetectionFrame:
    out = frame.copy()
    entities = [
        {
            "entities": [{"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5}]
            if text.startswith("Alice")
            else []
        }
        for text in frame[COL_TEXT]
    ]
    out[COL_FINAL_ENTITIES] = entities
    out[COL_ENTITIES_BY_VALUE] = [_build_entities_by_value(e) for e in entities]
    return DetectionFrame(out, [], tuple(range(len(out))))


def test_run_and_preview_preserve_source_paths() -> None:
    client = Anonymizer(detection_workflow=builtin_stub(_alice))
    config = AnonymizerConfig(replace=Redact())
    data = TraceInput(
        [["Alice", {"text": "Alice", "role": "user"}, {}, None], {"last": "Alice"}],
        {(0, (0,)): "drop", (0, (1, "role")): "preserve"},
    )
    full = client.run(config=config, data=data)
    sample = client.preview(config=config, data=data, num_records=1)
    assert sample.traces == full.traces[:1]
    assert not full.withheld
    assert "Alice" not in str(full.traces)
    assert isinstance(full.traces[0], list)
    assert full.traces[0][0]["role"] == "user"
    assert full.traces[0][1:] == [{}, None]
    assert [(leaf.path, leaf.outcome) for leaf in sample.inventory] == [
        ((0,), "dropped"),
        ((1, "text"), "resolved"),
        ((1, "role"), "preserved"),
    ]


@pytest.mark.parametrize("preview", [False, True])
def test_missing_last_detection_withholds_only_its_trace(preview: bool) -> None:
    def detect(frame: pd.DataFrame, **_: object) -> DetectionFrame:
        out = _alice(frame).dataframe.iloc[:-1].iloc[::-1]
        return DetectionFrame(out, [], tuple(reversed(range(len(out)))))

    client = Anonymizer(detection_workflow=builtin_stub(detect))
    data = TraceInput([["Alice", "Alice"], ["Alice", "Alice"]])
    config = AnonymizerConfig(replace=Redact())
    result = client.preview(config=config, data=data) if preview else client.run(config=config, data=data)
    assert result.traces[0] is not None and result.traces[1] is None
    assert set(result.withheld[1]) == {(1,)}
    assert "Alice" not in str(result.traces)


def test_empty_and_json_looking_strings() -> None:
    client = Anonymizer(detection_workflow=builtin_stub(_alice))
    data = TraceInput([["", {}, [], [{}], {"a": {}}, None, True, 1, '{"a": 1}']])
    assert client.run(config=AnonymizerConfig(replace=Redact()), data=data).traces == data.traces


@pytest.mark.parametrize(
    "key",
    [
        (0, (False,)),
        (False, (0,)),
        (0, (0.0,)),
        (0.0, (0,)),
        (0, -1),
        (0,),
        (0, ("0",)),
        (1, (0,)),
        (0, (-1,)),
        (0, (0, "x")),
    ],
)
def test_invalid_selector_never_preserves_a_leaf(key: Any) -> None:
    data = TraceInput([["Alice"]], {key: "preserve"})
    with pytest.raises(InvalidConfigError):
        bind(data)
    with pytest.raises(InvalidConfigError):
        Anonymizer(detection_workflow=builtin_stub(_alice)).preview(
            config=AnonymizerConfig(replace=Redact()), data=data, num_records=0
        )


@pytest.mark.parametrize("method", ["run", "run_with_detection"])
def test_override_runner_rejected_before_detection(method: str) -> None:
    detector = builtin_stub(_alice)
    runner = ReplacementWorkflow()
    setattr(runner, method, Mock(wraps=getattr(runner, method)))
    client = Anonymizer(detection_workflow=detector, replace_runner=runner)
    with pytest.raises(InvalidConfigError):
        client.run(config=AnonymizerConfig(replace=Redact()), data=TraceInput([["Alice"]]))
    assert isinstance(detector.detect_frame, Mock)
    detector.detect_frame.assert_not_called()


@pytest.mark.parametrize("preview", [False, True])
def test_public_id_cannot_redirect_a_field(preview: bool) -> None:
    client = Anonymizer(detection_workflow=builtin_stub(_alice))
    run = client._run_internal

    def swap(**kwargs: Any) -> AnonymizerResult:
        result = run(**kwargs)
        result.dataframe["id"] = ["1", "0"]
        assert result._outcome_ids == ("0", "1")
        return result

    data = TraceInput([["Alice A"], ["Alice B"]])
    config = AnonymizerConfig(replace=Redact())
    with patch.object(client, "_run_internal", side_effect=swap):
        result = client.preview(config=config, data=data) if preview else client.run(config=config, data=data)
    assert result.traces == [["[REDACTED_FIRST_NAME] A"], ["[REDACTED_FIRST_NAME] B"]]


def test_unplaced_internal_id_withholds_only_its_record() -> None:
    client = Anonymizer(detection_workflow=builtin_stub(_alice))
    run = client._run_internal

    def unplace(**kwargs: Any) -> AnonymizerResult:
        result = run(**kwargs)
        result.trace_dataframe[RECORD_ID_COLUMN] = ["0", "unknown"]
        return result

    with patch.object(client, "_run_internal", side_effect=unplace):
        result = client.run(config=AnonymizerConfig(replace=Redact()), data=TraceInput([["Alice"], ["Alice"]]))
    assert result.traces == [["[REDACTED_FIRST_NAME]"], None]
    assert result.withheld == {1: {(0,): "unresolved"}}


def test_non_json_values_and_unsupported_replacement_are_rejected() -> None:
    with pytest.raises(InvalidConfigError):
        bind(TraceInput([[float("nan")]]))
    with pytest.raises(InvalidConfigError):
        Anonymizer(detection_workflow=builtin_stub(_alice)).run(
            config=AnonymizerConfig(replace=Annotate()), data=TraceInput([["Alice"]])
        )


@pytest.mark.parametrize("parent", ["preserve", "drop"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("limit", [None, 0, 1])
def test_conflict_outside_preview_rejects_before_detection(
    parent: Literal["preserve", "drop"], reverse: bool, limit: int | None
) -> None:
    detector = builtin_stub(_alice)
    client = Anonymizer(detection_workflow=detector)
    config = AnonymizerConfig(replace=Redact())
    data = TraceInput([["first"], ["second"]], {(1, ()): "preserve", (1, (0,)): "process"})
    if parent == "drop":
        data = TraceInput([["first"], [["second"]]], {(1, (0,)): "drop", (1, (0, 0)): "process"})
    if reverse:
        data.dispositions = dict(reversed(data.dispositions.items()))
    with pytest.raises(InvalidConfigError):
        if limit is None:
            client.run(config=config, data=data)
        else:
            client.preview(config=config, data=data, num_records=limit)
    assert isinstance(detector.detect_frame, Mock)
    detector.detect_frame.assert_not_called()


@pytest.mark.parametrize("preview", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_blank_members_are_local_without_shifting_other_ids(preview: bool, reverse: bool) -> None:
    blanks = ["", " \t\n", "\u00a0\u2003"]
    first = {"blank": blanks, "name": "Alice A"}
    if reverse:
        first = dict(reversed(first.items()))
    data = TraceInput([first, ["Alice B", "", "Alice C"]])
    sent = []

    def detect(frame: pd.DataFrame, **_: object) -> DetectionFrame:
        sent.extend(zip(frame[RECORD_ID_COLUMN], frame[COL_TEXT], strict=True))
        # The detector cannot return a row for a blank template. Also lose the last real answer.
        out = _alice(frame).dataframe
        kept = out.loc[out[COL_TEXT].str.strip().ne("") & out[COL_TEXT].ne("Alice C")]
        return DetectionFrame(kept.iloc[::-1], [], tuple(reversed(kept.index.tolist())))

    client = Anonymizer(detection_workflow=builtin_stub(detect))
    config = AnonymizerConfig(replace=Redact())
    result = client.preview(config=config, data=data) if preview else client.run(config=config, data=data)
    assert sent == [("0" if reverse else "3", "Alice A"), ("4", "Alice B"), ("6", "Alice C")]
    assert result.traces == [{"blank": blanks, "name": "[REDACTED_FIRST_NAME] A"}, None]
    assert result.withheld == {1: {(2,): "missing"}}
    assert len(result.inventory) == 7
    assert all(leaf.disposition == "process" for leaf in result.inventory)
    assert [leaf.outcome for leaf in result.inventory] == ["resolved"] * 6 + ["unresolved"]


@pytest.mark.parametrize("preview", [False, True])
def test_only_blank_members_need_no_detector(preview: bool) -> None:
    detector = builtin_stub(_alice)
    client = Anonymizer(detection_workflow=detector)
    config = AnonymizerConfig(replace=Redact())
    data = TraceInput([["", " \t", "\n", ""]], {(0, (2,)): "preserve", (0, (3,)): "drop"})
    result = client.preview(config=config, data=data) if preview else client.run(config=config, data=data)
    assert isinstance(detector.detect_frame, Mock)
    detector.detect_frame.assert_not_called()
    assert result.traces == [["", " \t", "\n"]]
    assert [leaf.outcome for leaf in result.inventory] == ["resolved", "resolved", "preserved", "dropped"]


@pytest.mark.parametrize("preview", [False, True])
@pytest.mark.parametrize("stable", [False, True])
def test_trace_session_rejected_even_when_all_members_are_blank(preview: bool, stable: bool) -> None:
    detector = builtin_stub(_alice)
    client = Anonymizer(detection_workflow=detector)
    call = client.preview if preview else client.run
    with pytest.raises(InvalidConfigError, match="without a Session"):
        call(
            config=AnonymizerConfig(replace=Redact()),
            data=TraceInput([[" "]]),
            session=Session(stable_replacements=stable),
        )
    assert isinstance(detector.detect_frame, Mock)
    detector.detect_frame.assert_not_called()


@pytest.mark.parametrize("preview", [False, True])
def test_unprotected_member_withholds_its_trace_despite_available_output(preview: bool) -> None:
    client = Anonymizer(detection_workflow=builtin_stub(_alice))
    run = client._run_internal

    def disqualify(**kwargs: Any) -> AnonymizerResult:
        result = run(**kwargs)
        assert result._outcomes is not None
        a, b, c = result._outcomes
        result._outcomes = (a, replace(b, protected=False), c)
        return result

    call = client.preview if preview else client.run
    with patch.object(client, "_run_internal", side_effect=disqualify):
        result = call(config=AnonymizerConfig(replace=Redact()), data=TraceInput([["Alice", "Alice"], ["Alice"]]))
    assert result.traces == [None, ["[REDACTED_FIRST_NAME]"]]
    assert result.withheld == {0: {(1,): "unresolved"}}


@pytest.mark.parametrize("preview", [False, True])
@pytest.mark.parametrize(
    "failure,status",
    [
        (exc, TaskStatusEnum.CANCELED)
        for exc in (
            KeyboardInterrupt,
            SystemExit,
            GeneratorExit,
            asyncio.CancelledError,
            concurrent.futures.CancelledError,
        )
    ]
    + [(RuntimeError, TaskStatusEnum.ERROR)],
)
def test_trace_projection_is_inside_single_call_boundary(
    preview: bool, failure: type[BaseException], status: TaskStatusEnum
) -> None:
    detector = builtin_stub(_alice)
    client = Anonymizer(detection_workflow=detector)
    call = client.preview if preview else client.run
    with (
        patch.object(client, "_validate_preflight_config", wraps=client._validate_preflight_config) as preflight,
        patch.object(client, "_maybe_emit_telemetry") as telemetry,
        patch.object(Binding, "release_result", side_effect=failure),
        pytest.raises(failure),
    ):
        call(config=AnonymizerConfig(replace=Redact()), data=TraceInput([["Alice", "Alice"]]))
    preflight.assert_called_once()
    assert isinstance(detector.detect_frame, Mock)
    detector.detect_frame.assert_called_once()
    telemetry.assert_called_once()
    assert telemetry.call_args.kwargs["task"] == (TaskEnum.PREVIEW if preview else TaskEnum.BATCH)
    assert telemetry.call_args.kwargs["status"] == status


_NAMES = {"Alice": "Maya", "Beth": "Tess", "Dave": "Noah"}


class _Fields:
    def __init__(self, omit: str | None = None) -> None:
        self.omit = omit
        self.calls: list[list[str]] = []

    def run(self, dataframe: pd.DataFrame, **_: object) -> DetectorResult:
        self.calls.append(dataframe[RECORD_ID_COLUMN].tolist())
        return DetectorResult(
            rows=tuple(
                DetectorRow(key, (DetectedSpan(0, len(text), "first_name", text),))
                for key, text in reversed(list(zip(dataframe[RECORD_ID_COLUMN], dataframe[COL_TEXT], strict=True)))
                if text != self.omit
            )
        )


@pytest.mark.parametrize("preview", [False, True])
@pytest.mark.parametrize("fault", ["none", "omitted", "forged", "duplicate", "error", "int_protected", "int_available"])
def test_only_returned_trace_uses_reach_the_session(preview: bool, fault: str) -> None:
    detector = _Fields("Beth" if fault == "omitted" else None)
    client = Anonymizer(detection_workflow=detector)
    call = client.preview if preview else client.run
    run = client._run_internal
    data = TraceInput([{"subject": "Alice", "body": [" ", "Beth"]}, ["Dave", "Alice"]])
    config = AnonymizerConfig(replace=Substitute(consistency="session"))
    session = Session(stable_replacements=True)

    def project(**kwargs: Any) -> AnonymizerResult:
        result = run(**kwargs)
        assert session.size == 0
        frame = result.trace_dataframe
        if fault == "forged":
            frame.loc[frame[RECORD_ID_COLUMN] == "2", f"{result.resolved_text_column}_replaced"] = "Beth"
        if fault in ("error", "int_protected", "int_available"):
            assert result._outcomes is not None
            overrides: dict[str, Any] = (
                {"error": RuntimeError()} if fault == "error" else {fault.removeprefix("int_"): 1}
            )
            a, b, c, d = result._outcomes
            result._outcomes = a, replace(b, **overrides), c, d
        if fault == "duplicate":
            frame[RECORD_ID_COLUMN] = ["0", "3", "3", "4"]
            result._outcome_ids = ("0", "3", "3", "4")
        return result

    first = {"subject": "Maya", "body": [" ", "Tess"]}
    second = ["Noah", "Maya"]
    with (
        patch.object(client._replace_runner, "_llm_workflow", SlotAnswers(_NAMES)),
        patch.object(client, "_run_internal", side_effect=project),
    ):
        result = call(config=config, data=data, session=session)
    assert detector.calls == [["0", "2", "3", "4"]]
    if fault == "duplicate":
        assert result.traces == [None, None] and session.revision == 0
        return
    assert result.traces == [first if fault == "none" else None, second]
    if fault != "none":
        assert result.withheld == {0: {("body", 1): "missing" if fault == "omitted" else "unresolved"}}
    # The first use of Alice was in a potentially withheld trace. Only Beth is private to that trace.
    wire = session.snapshot().to_bytes()
    restored = Session.restore(SessionSnapshot.from_bytes(wire))
    answers = SlotAnswers(_NAMES)
    with patch.object(client._replace_runner, "_llm_workflow", answers):
        warm = call(config=config, data=TraceInput([data.traces[1]]), session=restored)
    assert warm.traces == [second] and not answers.calls
    assert restored.snapshot().to_bytes() == wire
    assert restored.size == (3 if fault == "none" else 2)


@pytest.mark.parametrize("preview", [False, True])
def test_record_substitution_issues_one_slot_per_record_and_previews_whole_records(preview: bool) -> None:
    detector = _Fields()
    client = Anonymizer(detection_workflow=detector)
    data = TraceInput([["Alice", "Alice"], ["Alice"]])
    config = AnonymizerConfig(replace=Substitute())
    answers = SlotAnswers(_NAMES)
    with patch.object(client._replace_runner, "_llm_workflow", answers):
        if preview:
            result = client.preview(config=config, data=data, num_records=1)
        else:
            result = client.run(config=config, data=data)
    assert result.traces == ([["Maya", "Maya"]] if preview else [["Maya", "Maya"], ["Maya"]])
    assert sum(len(lines) for frame in answers.calls for lines in frame[COL_SLOTS_FOR_REPLACE]) == len(result.traces)


@pytest.mark.parametrize("point", ["projection", "telemetry"])
def test_projected_session_rolls_back_after_interrupt(point: str) -> None:
    client = Anonymizer(detection_workflow=_Fields())
    session = Session(stable_replacements=True)
    wire = session.snapshot().to_bytes()
    config = AnonymizerConfig(replace=Substitute(consistency="session"))
    target, name = (Binding, "release_result") if point == "projection" else (client, "_maybe_emit_telemetry")
    with (
        patch.object(client._replace_runner, "_llm_workflow", SlotAnswers(_NAMES)),
        patch.object(target, name, side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        client.run(config=config, data=TraceInput([["Alice"]]), session=session)
    assert session.snapshot().to_bytes() == wire


@pytest.mark.parametrize("preview", [False, True])
def test_trace_redact_requires_the_actual_protected_text(preview: bool) -> None:
    client = Anonymizer(detection_workflow=builtin_stub(_alice))
    call = client.preview if preview else client.run
    run = client._run_internal

    def changed(**kwargs: Any) -> AnonymizerResult:
        result = run(**kwargs)
        result.trace_dataframe.loc[1, f"{result.resolved_text_column}_replaced"] = "Alice"
        return result

    with patch.object(client, "_run_internal", side_effect=changed):
        result = call(config=AnonymizerConfig(replace=Redact()), data=TraceInput([["Alice", "Alice"], ["Alice"]]))
    assert result.traces == [None, ["[REDACTED_FIRST_NAME]"]]
    assert result.withheld == {0: {(1,): "unresolved"}}


def test_custom_redact_detector_receives_identical_issued_ids_for_run_and_preview() -> None:
    detector = _Fields("Beth")
    client = Anonymizer(detection_workflow=detector)
    config = AnonymizerConfig(replace=Redact())
    data = TraceInput([["Alice", "Beth"], ["Alice"]])
    full = client.run(config=config, data=data)
    sample = client.preview(config=config, data=data, num_records=2)
    assert full.traces == sample.traces == [None, ["[REDACTED_FIRST_NAME]"]]
    assert full.withheld == sample.withheld == {0: {(1,): "missing"}}
    assert detector.calls == [["0", "1", "2"], ["0", "1", "2"]]
