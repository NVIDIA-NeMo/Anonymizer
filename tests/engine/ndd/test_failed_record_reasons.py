# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
import time
from collections.abc import Collection, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import pandas as pd
import pytest
from data_designer.config import custom_column_generator
from data_designer.config.column_configs import CustomColumnConfig, ExpressionColumnConfig, LLMStructuredColumnConfig
from data_designer.config.column_types import ColumnConfigT
from data_designer.config.models import ChatCompletionInferenceParams, ModelConfig
from data_designer.config.run_config import RunConfig
from data_designer.engine.dataset_builders.errors import DatasetGenerationError
from data_designer.engine.models.errors import ModelAuthenticationError, ModelGenerationValidationFailureError
from data_designer.interface.data_designer import DataDesigner
from data_designer.interface.errors import DataDesignerGenerationError
from pydantic import BaseModel

from anonymizer.config.anonymizer_config import AnonymizerConfig, AnonymizerInput, Detect
from anonymizer.config.models import DetectionModelSelection
from anonymizer.config.regex import RegexRule
from anonymizer.config.replace_strategies import Redact
from anonymizer.engine.constants import CALLER_VALIDATOR_RAISED, COL_REGEX_ENTITIES, COL_TEXT, COL_VALIDATION_DECISIONS
from anonymizer.engine.detection import regex_detection
from anonymizer.engine.detection.caller_validation import CallerValidatorError
from anonymizer.engine.detection.detection_workflow import EntityDetectionWorkflow
from anonymizer.engine.detection.regex_detection import resolve_regex_rules
from anonymizer.engine.detection.result import DetectionFrame
from anonymizer.engine.errors import AnonymizerWorkflowError
from anonymizer.engine.ndd import adapter
from anonymizer.engine.ndd.adapter import RECORD_ID_COLUMN, NddAdapter, WorkflowRunResult
from anonymizer.engine.workflow_columns.detection.config import RegexDetectionConfig
from anonymizer.interface.anonymizer import Anonymizer
from anonymizer.measurement import MeasurementConfig, configured_measurement_session
from tests.conftest import detection_context
from tests.detector_results import builtin_stub
from tests.engine.ndd.stub_provider import COMPLETE, Script, cut_off, stub_provider

_PREFIX = "Record missing from workflow output"
_UNTRACED = f"{_PREFIX}: not completed: no error was recorded for this row; other rows in the run failed"
_COLUMN = "_sensitivity_disposition"
_MODEL = "stub-model"


class _Disposition(BaseModel):
    label: str
    score: int


def _inputs(count: int, *, bad: Collection[int], slow: Collection[int] = ()) -> pd.DataFrame:
    """Rows whose text is long, distinct and absent from every error message."""
    return pd.DataFrame(
        {
            COL_TEXT: [
                f"Hollingsworth-Featherstonehaugh {index} lives at {index * 17} Marlborough Crescent"
                f"{' FAILS' if index in bad else ''}{' SLOW' if index in slow else ''}"
                for index in range(count)
            ]
        }
    )


def _columns(*names: str, alias: str = "m") -> list[ColumnConfigT]:
    return [
        LLMStructuredColumnConfig(
            name=name, prompt="Classify: {{ " + COL_TEXT + " }}", model_alias=alias, output_format=_Disposition
        )
        for name in names
    ]


def _echo_when_failing(prompt: str) -> tuple[int, str, str] | None:
    # Cut-off output that quotes the input, as a real truncated reply can.
    if "FAILS" not in prompt:
        return None
    return cut_off(prompt[: prompt.index("FAILS")][-60:])


def _run(
    tmp_path: Path,
    script: Script,
    df: pd.DataFrame,
    *,
    columns: list[ColumnConfigT] | None = None,
    run_config: RunConfig | None = None,
    collector: bool = False,
    preview_num_records: int | None = None,
    health_check: bool = True,
    alias: str = "m",
) -> tuple[pd.DataFrame, WorkflowRunResult]:
    with stub_provider(script) as provider:
        data_designer = DataDesigner(
            artifact_path=tmp_path / "artifacts", model_providers=[provider], auto_configure_logging=False
        )
        if run_config is not None:
            data_designer.set_run_config(run_config)
        adapter = NddAdapter(data_designer)
        with _measurement(tmp_path, enabled=collector):
            result = adapter.run_workflow(
                df,
                model_configs=[
                    ModelConfig(alias=alias, model=_MODEL, provider="stub", skip_health_check=not health_check)
                ],
                columns=columns or _columns(_COLUMN),
                workflow_name="probe",
                preview_num_records=preview_num_records,
            )
    return adapter._attach_record_ids(df), result


@contextmanager
def _measurement(tmp_path: Path, *, enabled: bool) -> Generator[None]:
    if not enabled:
        yield
        return
    config = MeasurementConfig(output_path=tmp_path / "measure.jsonl", dd_task_trace_path=tmp_path / "tasks.jsonl")
    with configured_measurement_session(config):
        yield


def _reasons_by_position(tagged: pd.DataFrame, result: WorkflowRunResult) -> dict[int, str]:
    position = {record_id: index for index, record_id in enumerate(tagged[RECORD_ID_COLUMN])}
    return {position[record.record_id]: record.reason for record in result.failed_records}


def _assert_quotes_no_input(reasons: list[str], df: pd.DataFrame) -> None:
    for reason in reasons:
        for text in df[COL_TEXT]:
            assert not any(text[start : start + 13] in reason for start in range(len(text) - 12)), reason


def _fail_marked_rows(model: str, prompt: str, _earlier: int) -> tuple[int, str, str]:
    return _echo_when_failing(prompt) or COMPLETE


@pytest.mark.parametrize("collector", [False, True])
def test_truncated_output_reason_names_column_and_cause(tmp_path: Path, collector: bool) -> None:
    df = _inputs(6, bad={1, 3, 4})

    tagged, result = _run(tmp_path, _fail_marked_rows, df, collector=collector)

    reasons = _reasons_by_position(tagged, result)
    assert sorted(reasons) == [1, 3, 4]
    for reason in reasons.values():
        assert reason.startswith(f"{_PREFIX}: {_COLUMN} (alias m): ")
        assert "could not be parsed" in reason
        assert "max_tokens" in reason
        assert "Validation detail" not in reason
        assert len(reason) <= 500
    _assert_quotes_no_input(list(reasons.values()), df)


def test_reasons_are_identical_with_and_without_a_collector(tmp_path: Path) -> None:
    df = _inputs(6, bad={0, 2, 5})

    plain = _run(tmp_path / "plain", _fail_marked_rows, df)
    traced = _run(tmp_path / "traced", _fail_marked_rows, df, collector=True)

    assert _reasons_by_position(*plain) == _reasons_by_position(*traced)
    assert len(_reasons_by_position(*plain)) == 3


def test_reasons_map_to_rows_across_row_groups(tmp_path: Path) -> None:
    df = _inputs(7, bad={1, 4, 6})

    tagged, result = _run(tmp_path, _fail_marked_rows, df, run_config=RunConfig(buffer_size=3))

    reasons = _reasons_by_position(tagged, result)
    assert sorted(reasons) == [1, 4, 6]
    assert all(reason.startswith(f"{_PREFIX}: {_COLUMN} (alias m): ") for reason in reasons.values())


@pytest.mark.parametrize("collector", [False, True])
def test_early_shutdown_rows_without_a_trace_get_the_untraced_reason(tmp_path: Path, collector: bool) -> None:
    # Rows 0-1 finish first, rows 2-7 fail next and trip the shutdown, rows 8-11 are still running.
    df = _inputs(12, bad=set(range(2, 8)), slow=set(range(8, 12)))

    def script(_model: str, prompt: str, _earlier: int) -> tuple[int, str, str]:
        if "SLOW" in prompt:
            time.sleep(2.0)
        failing = _echo_when_failing(prompt)
        if failing is not None:
            time.sleep(0.5)
            return failing
        return COMPLETE

    tagged, result = _run(
        tmp_path,
        script,
        df,
        run_config=RunConfig(shutdown_error_window=4, shutdown_error_rate=0.5, max_in_flight_tasks=64),
        collector=collector,
    )

    reasons = _reasons_by_position(tagged, result)
    explained = {position: reason for position, reason in reasons.items() if not reason.startswith(_UNTRACED)}
    assert 0 not in reasons and 1 not in reasons
    assert all(reasons[position] == _UNTRACED for position in range(8, 12))
    assert explained, "expected rows that failed before the shutdown to carry their cause"
    assert all(position in range(2, 8) for position in explained)
    assert all(
        reason.startswith(f"{_PREFIX}: {_COLUMN} (alias m): ") and "max_tokens" in reason
        for reason in explained.values()
    )
    _assert_quotes_no_input(list(reasons.values()), df)


def test_row_that_recovers_then_fails_names_the_later_column(tmp_path: Path) -> None:
    df = _inputs(3, bad=set())
    df.loc[1, COL_TEXT] += " FLAKY"

    def script(_model: str, prompt: str, earlier: int) -> tuple[int, str, str]:
        if "FLAKY" not in prompt:
            return COMPLETE
        if "first_step" in prompt and earlier < 4:
            return 503, "temporarily unavailable", ""
        if "second_step" in prompt:
            return cut_off()
        return COMPLETE

    columns: list[ColumnConfigT] = [
        LLMStructuredColumnConfig(
            name="first_step", prompt="first_step: {{ " + COL_TEXT + " }}", model_alias="m", output_format=_Disposition
        ),
        LLMStructuredColumnConfig(
            name="second_step",
            prompt="second_step after {{ first_step.label }}: {{ " + COL_TEXT + " }}",
            model_alias="m",
            output_format=_Disposition,
        ),
    ]

    tagged, result = _run(tmp_path, script, df, columns=columns)

    reasons = _reasons_by_position(tagged, result)
    assert list(reasons) == [1]
    assert "first_step" not in reasons[1]
    assert reasons[1].startswith(f"{_PREFIX}: second_step (alias m): ")


@custom_column_generator(required_columns=[COL_TEXT])
def _fail_echoing_input(row: dict[str, Any]) -> dict[str, Any]:
    if "FAILS" in row[COL_TEXT]:
        raise KeyError(row[COL_TEXT])
    row["checked"] = "yes"
    return row


@custom_column_generator(required_columns=[COL_TEXT], model_aliases=["m"])
def _parse_with_failing_parser(row: dict[str, Any], generator_params: None, models: dict[str, Any]) -> dict[str, Any]:
    def parser(_reply: str) -> str:
        raise ValueError(f"cannot use {row[COL_TEXT]!r}")

    if "FAILS" in row[COL_TEXT]:
        models["m"].generate(prompt=row[COL_TEXT], parser=parser)
    row["parsed"] = "yes"
    return row


def _fail_marked_rows_with_plain_reply(_model: str, _prompt: str, _earlier: int) -> tuple[int, str, str]:
    return 200, "plain reply", "stop"


@pytest.mark.parametrize("collector", [False, True])
def test_unclassified_error_reason_names_the_column_without_message_text(tmp_path: Path, collector: bool) -> None:
    df = _inputs(4, bad={1, 2})
    columns: list[ColumnConfigT] = [CustomColumnConfig(name="checked", generator_function=_fail_echoing_input)]

    tagged, result = _run(tmp_path, _fail_marked_rows, df, columns=columns, collector=collector)

    reasons = _reasons_by_position(tagged, result)
    assert sorted(reasons) == [1, 2]
    for reason in reasons.values():
        assert reason == f"{_PREFIX}: checked: generation failed"
    _assert_quotes_no_input(list(reasons.values()), df)


def test_context_window_error_reason_does_not_quote_the_provider_message(tmp_path: Path) -> None:
    df = _inputs(3, bad={1})

    def script(_model: str, prompt: str, _earlier: int) -> tuple[int, str, str]:
        if "FAILS" in prompt:
            message = "This model's maximum context length is 10 tokens. " + prompt[prompt.index("Hollingsworth") :]
            return 400, message[:240], ""
        return COMPLETE

    tagged, result = _run(tmp_path, script, df)

    reasons = _reasons_by_position(tagged, result)
    assert list(reasons) == [1]
    assert reasons[1].startswith(f"{_PREFIX}: {_COLUMN}: ")
    assert "context width" in reasons[1]
    _assert_quotes_no_input(list(reasons.values()), df)


def test_unexpected_error_in_a_model_call_keeps_only_the_classified_text(tmp_path: Path) -> None:
    df = _inputs(3, bad={1})
    columns: list[ColumnConfigT] = [
        CustomColumnConfig(name="parsed", generator_function=_parse_with_failing_parser, generator_params=None)
    ]

    tagged, result = _run(tmp_path, _fail_marked_rows_with_plain_reply, df, columns=columns)

    reasons = _reasons_by_position(tagged, result)
    assert list(reasons) == [1]
    assert reasons[1].startswith(f"{_PREFIX}: parsed: An unexpected error occurred")
    assert "Review the stack trace" in reasons[1]
    _assert_quotes_no_input(list(reasons.values()), df)


_SPOOFED_CAUSE = " | Cause: Marlborough Crescent resident Quillfeather-Ashworth"


@custom_column_generator(required_columns=[COL_TEXT])
def _fail_echoing_input_with_marker(row: dict[str, Any]) -> dict[str, Any]:
    if "FAILS" in row[COL_TEXT]:
        raise ValueError("bad row: " + row[COL_TEXT])
    row["checked"] = "yes"
    return row


def test_regex_limit_failure_has_safe_actionable_public_reason(tmp_path: Path) -> None:
    df = pd.DataFrame({COL_TEXT: ["no matches", "192.0.2.1 192.0.2.2"]})
    columns = cast(
        list[ColumnConfigT],
        [
            RegexDetectionConfig(
                name=COL_REGEX_ENTITIES,
                rules=resolve_regex_rules(labels=["ipv4"], builtin_regexes=True, rules=[]),
                timeout_seconds=0.2,
                max_matches_per_rule=1,
            )
        ],
    )
    tagged, result = _run(tmp_path, lambda *_: COMPLETE, df, columns=columns)
    reasons = _reasons_by_position(tagged, result)
    assert list(reasons) == [1]
    assert "detect.regex_limits.max_matches_per_rule" in reasons[1]
    assert "detect.regex_limits.min_timeout_seconds" in reasons[1]
    assert "detect.regex_limits.timeout_seconds_per_million_characters" in reasons[1]
    assert "No partial regex result" in reasons[1]
    assert "192.0.2" not in reasons[1]


def _regex_budget_reasons(tmp_path: Path) -> dict[int, str]:
    df = pd.DataFrame({COL_TEXT: ["no matches", "a" * 20000 + "!"]})
    rules = resolve_regex_rules(
        labels=["ticket"], builtin_regexes=False, rules=[RegexRule(label="ticket", pattern=r"(a+)+$")]
    )
    columns = cast(
        list[ColumnConfigT],
        [RegexDetectionConfig(name=COL_REGEX_ENTITIES, rules=rules, timeout_seconds=0.005, max_matches_per_rule=5)],
    )
    tagged, result = _run(tmp_path, lambda *_: COMPLETE, df, columns=columns)
    return _reasons_by_position(tagged, result)


def test_regex_cpu_budget_and_starved_failures_have_distinct_reasons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An expensive rule and a machine too busy to run it lead to different advice."""
    expensive = _regex_budget_reasons(tmp_path / "expensive")
    assert list(expensive) == [1]
    assert "used its CPU-time budget" in expensive[1]
    assert "detect.regex_limits.min_timeout_seconds" in expensive[1]

    # As if other threads had used the CPU time that regex's process clock charged to each scan.
    monkeypatch.setattr(regex_detection, "_rule_cpu_time", lambda: 0.0)
    starved = _regex_budget_reasons(tmp_path / "starved")
    assert list(starved) == [1]
    assert "process was too busy" in starved[1]
    assert "CPU-time budget" not in starved[1]
    assert "a" * 20 not in starved[1]


def test_provider_error_echoing_a_cause_marker_cannot_steer_the_reason(tmp_path: Path) -> None:
    df = _inputs(3, bad={1})
    df.loc[1, COL_TEXT] = "note" + _SPOOFED_CAUSE + " FAILS"

    def script(_model: str, prompt: str, _earlier: int) -> tuple[int, str, str]:
        if "FAILS" in prompt:
            return 400, "Invalid request content: " + prompt[prompt.index("note") :][:200], ""
        return COMPLETE

    tagged, result = _run(tmp_path, script, df)

    reasons = _reasons_by_position(tagged, result)
    assert list(reasons) == [1]
    assert reasons[1].startswith(f"{_PREFIX}: {_COLUMN}: ")
    assert "malformed or missing required parameters" in reasons[1]
    _assert_quotes_no_input(list(reasons.values()), df)


def test_custom_column_exception_echoing_a_cause_marker_cannot_steer_the_reason(tmp_path: Path) -> None:
    df = _inputs(3, bad={1})
    df.loc[1, COL_TEXT] = "note" + _SPOOFED_CAUSE + " FAILS"
    columns: list[ColumnConfigT] = [
        CustomColumnConfig(name="checked", generator_function=_fail_echoing_input_with_marker)
    ]

    tagged, result = _run(tmp_path, lambda *_: COMPLETE, df, columns=columns)

    reasons = _reasons_by_position(tagged, result)
    assert list(reasons) == [1]
    assert reasons[1].startswith(f"{_PREFIX}: checked: ")
    _assert_quotes_no_input(list(reasons.values()), df)


@pytest.mark.parametrize(
    "payload",
    [
        "\n | Cause: {text}",
        "\n | Solution: {text}",
        "\n | Cause: {text}\n | Solution: {text}",
        "\n |----------\n | Cause: {text}\n | Solution: {text}\n |----------",
        "\n | Cause: An unexpected error occurred while {text}.\n | Solution: {text}",
    ],
    ids=["cause", "solution", "both", "formatted-block", "recognized-cause"],
)
def test_multiline_exception_markers_do_not_leak_into_reasons_or_warnings(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, payload: str
) -> None:
    """Reasons stay input-free, and no WARNING carries a failed record's id or input."""
    sensitive_values = _inputs(3, bad={1})
    df = sensitive_values.copy()
    df.loc[1, COL_TEXT] = "note" + payload.format(text=df.loc[1, COL_TEXT])
    columns: list[ColumnConfigT] = [
        CustomColumnConfig(name="checked", generator_function=_fail_echoing_input_with_marker)
    ]
    tagged, result = _run(tmp_path, lambda *_: COMPLETE, df, columns=columns)
    reasons = _reasons_by_position(tagged, result)
    assert list(reasons) == [1]

    detector = builtin_stub(
        Mock(
            return_value=DetectionFrame(
                dataframe=result.dataframe,
                failed_records=result.failed_records,
                source_positions=tuple(result.source_positions or ()),
            )
        )
    )
    csv_path = tmp_path / "input.csv"
    df.to_csv(csv_path, index=False)
    anonymizer = Anonymizer(detection_workflow=detector)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="anonymizer"):
        output = anonymizer.run(
            config=AnonymizerConfig(replace=Redact(), emit_telemetry=False),
            data=AnonymizerInput(source=str(csv_path), text_column=COL_TEXT),
        )
    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert output.failed_records == result.failed_records
    assert not any(result.failed_records[0].record_id in message for message in warnings)
    _assert_quotes_no_input([*reasons.values(), *warnings], sensitive_values)


def test_row_dropped_without_an_error_keeps_the_generic_reason_when_other_errors_recovered(tmp_path: Path) -> None:
    df = _inputs(3, bad=set())
    df.loc[0, COL_TEXT] += " FLAKY"
    df.loc[1, COL_TEXT] += " DROP"

    def script(_model: str, prompt: str, earlier: int) -> tuple[int, str, str]:
        if "FLAKY" in prompt and earlier < 4:
            return 503, "temporarily unavailable", ""
        return COMPLETE

    columns: list[ColumnConfigT] = [
        *_columns(_COLUMN),
        # Renders empty for marked rows, which DataDesigner then drops without recording an error.
        ExpressionColumnConfig(name="screened", expr="{% if 'DROP' not in " + COL_TEXT + " %}kept{% endif %}"),
    ]

    tagged, result = _run(tmp_path, script, df, columns=columns, collector=True)

    assert _reasons_by_position(tagged, result) == {1: _PREFIX}


def test_row_dropped_without_an_error_gets_the_untraced_reason(tmp_path: Path) -> None:
    df = _inputs(3, bad={0})
    df.loc[1, COL_TEXT] += " DROP"
    columns: list[ColumnConfigT] = [
        *_columns(_COLUMN),
        ExpressionColumnConfig(name="screened", expr="{% if 'DROP' not in " + COL_TEXT + " %}kept{% endif %}"),
    ]

    tagged, result = _run(
        tmp_path, _fail_marked_rows, df, columns=columns, run_config=RunConfig(disable_early_shutdown=True)
    )

    reasons = _reasons_by_position(tagged, result)
    assert set(reasons) == {0, 1}
    cause = reasons[0].removeprefix(f"{_PREFIX}: ")
    assert "max_tokens" in cause
    assert reasons[1] == _UNTRACED
    _assert_quotes_no_input(list(reasons.values()), df)


def test_untraced_row_warning_omits_the_alias_the_failed_record_names(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    alias = "configured-alias-7f3a"
    df = _inputs(3, bad={0})
    df.loc[1, COL_TEXT] += " DROP"
    columns: list[ColumnConfigT] = [
        *_columns(_COLUMN, alias=alias),
        ExpressionColumnConfig(name="screened", expr="{% if 'DROP' not in " + COL_TEXT + " %}kept{% endif %}"),
    ]

    with caplog.at_level(logging.DEBUG, logger="anonymizer"):
        tagged, result = _run(
            tmp_path,
            _fail_marked_rows,
            df,
            columns=columns,
            run_config=RunConfig(disable_early_shutdown=True),
            alias=alias,
        )

    reasons = _reasons_by_position(tagged, result)
    assert reasons[0].startswith(f"{_PREFIX}: {_COLUMN} (alias {alias}): ")
    assert reasons[1] == _UNTRACED
    warnings = [record.getMessage() for record in caplog.records if "no recorded error" in record.getMessage()]
    assert warnings, "expected the untraced-row warning"
    assert all(alias not in record.getMessage() for record in caplog.records if record.name.startswith("anonymizer"))


def test_most_common_cause_breaks_ties_by_first_recorded_cause() -> None:
    reasons = [f"{_PREFIX}: b: x", f"{_PREFIX}: a: y", f"{_PREFIX}: a: y", f"{_PREFIX}: b: x"]

    assert adapter._most_common_cause(reasons) == "b: x"


def test_concurrent_column_failures_keep_the_permanent_cause(tmp_path: Path) -> None:
    # Row 1: "truncated" is cut off (permanent) while "flaky" is still waiting on a 503. The 503 lands after the row
    # is dropped, and the flaky retry on row 2 keeps the row group open, so "flaky" is re-dispatched on the dropped
    # row 1 and reported as ok.
    df = _inputs(3, bad=set())
    df.loc[1, COL_TEXT] += " BOTH"
    df.loc[2, COL_TEXT] += " FLAKY"

    def script(_model: str, prompt: str, earlier: int) -> tuple[int, str, str]:
        if "BOTH" in prompt and "truncated:" in prompt:
            return cut_off()
        if ("BOTH" in prompt or ("FLAKY" in prompt and earlier < 4)) and "flaky:" in prompt:
            time.sleep(0.6)
            return 503, "temporarily unavailable", ""
        return COMPLETE

    columns: list[ColumnConfigT] = [
        LLMStructuredColumnConfig(
            name=name, prompt=name + ": {{ " + COL_TEXT + " }}", model_alias="m", output_format=_Disposition
        )
        for name in ("truncated", "flaky")
    ]

    tagged, result = _run(tmp_path, script, df, columns=columns)

    reasons = _reasons_by_position(tagged, result)
    assert list(reasons) == [1]
    assert reasons[1].startswith(f"{_PREFIX}: truncated (alias m): ") and "max_tokens" in reasons[1]


def test_detector_offset_mismatch_reason_is_reported(tmp_path: Path) -> None:
    text = "Hollingsworth-Featherstonehaugh lives at 17 Marlborough Crescent"
    healthy = "Quillfeather-Ashworth was born in Lancaster"

    def script(model: str, prompt: str, _earlier: int) -> tuple[int, str, str]:
        if model == "gliner":
            if healthy in prompt:
                return 200, json.dumps({"entities": []}), "stop"
            # In-range offsets whose span holds different text than the detector claims.
            entity = {"text": "Marlborough", "label": "street_address", "start": 0, "end": 13, "score": 0.9}
            return 200, json.dumps({"entities": [entity]}), "stop"
        return 200, json.dumps({"decisions": [], "entities": []}), "stop"

    with stub_provider(script) as provider:
        data_designer = DataDesigner(
            artifact_path=tmp_path / "artifacts", model_providers=[provider], auto_configure_logging=False
        )
        result = EntityDetectionWorkflow(NddAdapter(data_designer)).detect_and_validate_entities(
            pd.DataFrame({COL_TEXT: [text, healthy]}),
            options=Detect(gliner_threshold=0.3).resolve(),
            context=detection_context(
                [
                    ModelConfig(alias="gliner", model="gliner", provider="stub"),
                    ModelConfig(alias="llm", model="llm", provider="stub"),
                ],
                DetectionModelSelection(
                    entity_detector="gliner", entity_validator="llm", entity_augmenter="llm", latent_detector="llm"
                ),
            ),
        )

    assert [record.step for record in result.failed_records] == ["entity-detection"]
    reason = result.failed_records[0].reason
    assert reason.startswith(_PREFIX)
    assert "does not match the source span" in reason
    assert text not in reason


def test_cut_off_augmenter_reply_names_the_column_alias_and_max_tokens(tmp_path: Path) -> None:
    text = "Hollingsworth-Featherstonehaugh lives at 17 Marlborough Crescent"
    healthy = "Quillfeather-Ashworth was born in Lancaster"

    def script(model: str, prompt: str, _earlier: int) -> tuple[int, str, str]:
        if model == "gliner":
            return 200, json.dumps({"entities": []}), "stop"
        if model == "augmenter-model" and "Marlborough" in prompt:
            return cut_off("Hollingsworth")  # finish_reason "length", as a reply that ran out of max_tokens
        return 200, json.dumps({"decisions": [], "entities": []}), "stop"

    with stub_provider(script) as provider:
        data_designer = DataDesigner(
            artifact_path=tmp_path / "artifacts", model_providers=[provider], auto_configure_logging=False
        )
        result = EntityDetectionWorkflow(NddAdapter(data_designer)).detect_and_validate_entities(
            pd.DataFrame({COL_TEXT: [text, healthy]}),
            options=Detect(gliner_threshold=0.3).resolve(),
            context=detection_context(
                [
                    ModelConfig(alias="gliner", model="gliner", provider="stub"),
                    ModelConfig(alias="validator", model="validator-model", provider="stub"),
                    ModelConfig(
                        alias="augmenter",
                        model="augmenter-model",
                        provider="stub",
                        inference_parameters=ChatCompletionInferenceParams(max_tokens=8192),
                    ),
                ],
                DetectionModelSelection(
                    entity_detector="gliner",
                    entity_validator="validator",
                    entity_augmenter="augmenter",
                    latent_detector="validator",
                ),
            ),
        )

    assert [record.reason for record in result.failed_records] == [
        f"{_PREFIX}: _augmented_entities (alias augmenter): reply could not be parsed into the requested format "
        "because it was cut off at max_tokens 8192; raise its max_tokens"
    ]


def test_detector_span_past_text_reason_is_reported(tmp_path: Path) -> None:
    text = "Hollingsworth-Featherstonehaugh lives at 17 Marlborough Crescent"
    healthy = "Quillfeather-Ashworth was born in Lancaster"

    def script(model: str, prompt: str, _earlier: int) -> tuple[int, str, str]:
        if model == "gliner":
            if healthy in prompt:
                return 200, json.dumps({"entities": []}), "stop"
            # Offsets that run past the end of the text.
            entity = {"text": "Crescent", "label": "street_address", "start": 56, "end": 66, "score": 0.9}
            return 200, json.dumps({"entities": [entity]}), "stop"
        return 200, json.dumps({"decisions": [], "entities": []}), "stop"

    with stub_provider(script) as provider:
        data_designer = DataDesigner(
            artifact_path=tmp_path / "artifacts", model_providers=[provider], auto_configure_logging=False
        )
        result = EntityDetectionWorkflow(NddAdapter(data_designer)).detect_and_validate_entities(
            pd.DataFrame({COL_TEXT: [text, healthy]}),
            options=Detect(gliner_threshold=0.3).resolve(),
            context=detection_context(
                [
                    ModelConfig(alias="gliner", model="gliner", provider="stub"),
                    ModelConfig(alias="llm", model="llm", provider="stub"),
                ],
                DetectionModelSelection(
                    entity_detector="gliner", entity_validator="llm", entity_augmenter="llm", latent_detector="llm"
                ),
            ),
        )

    assert [record.step for record in result.failed_records] == ["entity-detection"]
    reason = result.failed_records[0].reason
    assert reason.startswith(_PREFIX)
    assert reason.endswith(": Detector entity span [56, 66) ends past the source text of length 64")
    assert text not in reason


@pytest.mark.parametrize(
    "error",
    [
        "Detector entity span [Alice, 66) ends past the source text of length 64",
        "Detector entity span [56, 66) ends past the source text of length first_name",
        "Detector entity span 'Alice' ends past the source text",
        "Detector entity span [56, 66) ends past the source text of length \u0666\u0664",
    ],
)
def test_known_failure_allowlist_rejects_non_offset_content(error: str) -> None:
    assert adapter._KNOWN_FAILURE.search(error) is None


def test_known_failure_allowlist_keeps_only_offsets_and_length() -> None:
    error = "boom: Detector entity span [56, 66) ends past the source text of length 64 (text='Alice')"
    known = adapter._KNOWN_FAILURE.search(error)

    assert known is not None
    assert known.group(0) == "Detector entity span [56, 66) ends past the source text of length 64"


@pytest.mark.parametrize("preview", [False, True], ids=["create", "preview"])
@pytest.mark.parametrize("count", [1, 3])
def test_cut_off_on_every_row_fails_each_row_instead_of_the_workflow(tmp_path: Path, count: int, preview: bool) -> None:
    """A batch whose every reply is cut off, a single-record batch included, fails its rows as a partial batch does."""
    df = _inputs(count, bad=set(range(count)))

    tagged, result = _run(tmp_path, _fail_marked_rows, df, preview_num_records=count if preview else None)

    reasons = _reasons_by_position(tagged, result)
    assert sorted(reasons) == list(range(count))
    for reason in reasons.values():
        assert reason.startswith(f"{_PREFIX}: {_COLUMN}")
        assert "could not be parsed into the requested format" in reason
        assert "max_tokens" in reason
    assert result.dataframe.empty
    assert _COLUMN in result.dataframe.columns
    assert result.source_positions == ()


def _context_window_when_failing(_model: str, prompt: str, _earlier: int) -> tuple[int, str, str]:
    if "FAILS" in prompt:
        return 400, "This model's maximum context length is 10 tokens.", ""
    return COMPLETE


@pytest.mark.parametrize("preview", [False, True], ids=["create", "preview"])
@pytest.mark.parametrize("count", [1, 3])
def test_context_window_error_on_every_row_fails_each_row_instead_of_the_workflow(
    tmp_path: Path, count: int, preview: bool
) -> None:
    """A batch whose every request exceeds the model's context width, a single-record batch included, fails its rows
    as a partial batch does: the error is a property of each row's input."""
    df = _inputs(count, bad=set(range(count)))

    tagged, result = _run(
        tmp_path, _context_window_when_failing, df, preview_num_records=count if preview else None, health_check=False
    )

    reasons = _reasons_by_position(tagged, result)
    assert sorted(reasons) == list(range(count))
    for reason in reasons.values():
        assert reason.startswith(f"{_PREFIX}: {_COLUMN}: ")
        assert "context width" in reason
    _assert_quotes_no_input(list(reasons.values()), df)
    assert result.dataframe.empty
    assert _COLUMN in result.dataframe.columns
    assert result.source_positions == ()


def test_context_window_error_mixed_with_a_provider_refusal_still_fails_the_workflow(tmp_path: Path) -> None:
    """One row exceeds the context width and the other is refused by the provider: whichever fails first, the run
    raises."""
    df = _inputs(2, bad={0})

    def script(model: str, prompt: str, earlier: int) -> tuple[int, str, str]:
        return (
            _context_window_when_failing(model, prompt, earlier) if "FAILS" in prompt else (401, "invalid api key", "")
        )

    with pytest.raises(AnonymizerWorkflowError, match="context width|invalid or expired"):
        _run(tmp_path, script, df, run_config=RunConfig(disable_early_shutdown=True), health_check=False)


def test_context_window_error_mixed_with_a_cut_off_reply_fails_each_row_and_names_both_causes(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """One row exceeds the context width and the other's reply is cut off: both causes belong to their own row, so
    each row is a failed record with its own reason, and the warning does not claim one cause for all of them."""
    df = _inputs(2, bad={0, 1})

    def script(model: str, prompt: str, earlier: int) -> tuple[int, str, str]:
        if "lives at 0 " in prompt:
            return 400, "This model's maximum context length is 10 tokens.", ""
        return _fail_marked_rows(model, prompt, earlier)

    with caplog.at_level(logging.WARNING):
        tagged, result = _run(
            tmp_path, script, df, run_config=RunConfig(disable_early_shutdown=True), health_check=False
        )

    reasons = _reasons_by_position(tagged, result)
    assert sorted(reasons) == [0, 1]
    assert "context width" in reasons[0]
    assert "could not be parsed into the requested format" in reasons[1]
    _assert_quotes_no_input(list(reasons.values()), df)
    warnings = [r.getMessage() for r in caplog.records if r.getMessage().startswith("All 2 record(s)")]
    assert len(warnings) == 1
    assert "context width" in warnings[0] and "could not be parsed" in warnings[0]
    assert "because their inputs exceeded" not in warnings[0]


def test_cut_off_on_every_row_mixed_with_another_cause_still_fails_the_workflow(tmp_path: Path) -> None:
    """One row is cut off and the other is refused by the provider: whichever fails first, the run raises."""
    df = _inputs(2, bad={0})

    def script(_model: str, prompt: str, _earlier: int) -> tuple[int, str, str]:
        return _echo_when_failing(prompt) or (401, "invalid api key", "")

    with pytest.raises(AnonymizerWorkflowError, match="could not be parsed|invalid or expired"):
        _run(tmp_path, script, df, run_config=RunConfig(disable_early_shutdown=True), health_check=False)


_UNPARSED_TRACE_ERROR = (
    "  |----------\n  | Cause: The model output from 'stub-model' could not be parsed into the requested format "
    "while running generation.\n  | Solution: The response appears to have been cut off because it reached "
    "max_tokens.\n  |----------"
)


_WIDTH_TRACE_ERROR = (
    "Error\n  | Cause: The input data for model m was found to exceed its supported context width while running "
    "generation for column 'c'.\n"
)
_VIEW_TRACE_ERROR = (
    "Generator failed for column 'aug' during cell generation: augment: view 1 of 2 failed after 3 attempt(s) "
    "(ViewReplyError)"
)
_TIMEOUT_TRACE_ERROR = "Error\n  | Cause: The request to model m timed out while running generation for column 'c'.\n"


def _row_trace(row: int, column: str, status: str, error: str | None = None) -> Any:
    return {"column": column, "row_group": 0, "row_index": row, "status": status, "error": error}


def test_the_warning_counts_a_failed_view_beside_a_context_width_row_as_a_mix() -> None:
    """A failed view has no cause line; it still dropped its row for another cause, so the warning must not say
    every record exceeded the context width."""
    traces = [_row_trace(0, "aug", "error", _WIDTH_TRACE_ERROR), _row_trace(1, "aug", "error", _VIEW_TRACE_ERROR)]
    assert adapter._VIEW_REPLY_FAILURE.fullmatch(_VIEW_TRACE_ERROR)

    assert adapter._row_drop_causes(traces, record_count=2, buffer_size=2) == {
        adapter._OVER_WIDTH: 1,
        adapter._VIEW_UNREAD: 1,
    }


@pytest.mark.parametrize("recovered", [_TIMEOUT_TRACE_ERROR, _UNPARSED_TRACE_ERROR], ids=["timeout", "unparsed"])
def test_the_warning_ignores_an_error_that_recovered_before_every_row_exceeded_the_context_width(
    recovered: str,
) -> None:
    """An error on another column that later succeeded dropped no row, so every record still failed for the
    context width alone."""
    traces = [
        _row_trace(0, "det", "error", recovered),
        _row_trace(0, "det", "ok"),
        _row_trace(0, "aug", "error", _WIDTH_TRACE_ERROR),
        _row_trace(1, "aug", "error", _WIDTH_TRACE_ERROR),
    ]

    assert adapter._row_drop_causes(traces, record_count=2, buffer_size=2) == {adapter._OVER_WIDTH: 2}


_AUTH_TRACE_ERROR = (
    "  |----------\n  | Cause: The API key provided for model 'stub-model' was found to be invalid or expired "
    "while running generation.\n  |----------"
)


def _all_rows_dropped(trace_errors: list[str]) -> tuple[DataDesignerGenerationError, Mock]:
    """A zero-record raise whose cause is an unparsed reply, with one failed trace per row carrying ``trace_errors``."""
    cause = ModelGenerationValidationFailureError(_UNPARSED_TRACE_ERROR)
    builder = Mock(first_non_retryable_error=cause, actual_num_records=0, early_shutdown=False)
    builder.task_traces = [
        {"column": _COLUMN, "row_group": 0, "row_index": index, "status": "error", "error": error}
        for index, error in enumerate(trace_errors)
    ]
    exc = DataDesignerGenerationError("zero records")
    exc.__cause__ = cause
    return exc, builder


def test_all_rows_unparsed_is_row_level_only_when_every_row_failed_that_way() -> None:
    """The classifier itself, without scheduling order: a second row refused by the provider keeps the raise."""
    exc, builder = _all_rows_dropped([_UNPARSED_TRACE_ERROR, _UNPARSED_TRACE_ERROR])
    assert adapter._every_row_dropped(exc, builder, record_count=2, buffer_size=2) == (
        builder.task_traces,
        {adapter._UNPARSED: 2},
    )

    exc, builder = _all_rows_dropped([_UNPARSED_TRACE_ERROR, _AUTH_TRACE_ERROR])
    assert adapter._every_row_dropped(exc, builder, record_count=2, buffer_size=2) is None

    exc, builder = _all_rows_dropped([_UNPARSED_TRACE_ERROR])
    assert adapter._every_row_dropped(exc, builder, record_count=2, buffer_size=2) is None

    exc, builder = _all_rows_dropped([_UNPARSED_TRACE_ERROR, _UNPARSED_TRACE_ERROR])
    builder.early_shutdown = True
    assert adapter._every_row_dropped(exc, builder, record_count=2, buffer_size=2) is None

    exc, builder = _all_rows_dropped([_UNPARSED_TRACE_ERROR, _UNPARSED_TRACE_ERROR])
    builder.actual_num_records = 1
    assert adapter._every_row_dropped(exc, builder, record_count=2, buffer_size=2) is None

    # The raise names an unparsed reply that is not the run's first non-retryable error.
    exc, builder = _all_rows_dropped([_UNPARSED_TRACE_ERROR, _UNPARSED_TRACE_ERROR])
    builder.first_non_retryable_error = ModelGenerationValidationFailureError(_UNPARSED_TRACE_ERROR)
    assert adapter._every_row_dropped(exc, builder, record_count=2, buffer_size=2) is None

    # A cause that is not a validation failure, even when every trace reads as one.
    exc, builder = _all_rows_dropped([_UNPARSED_TRACE_ERROR, _UNPARSED_TRACE_ERROR])
    other = ModelAuthenticationError(_AUTH_TRACE_ERROR)
    exc.__cause__ = other
    builder.first_non_retryable_error = other
    assert adapter._every_row_dropped(exc, builder, record_count=2, buffer_size=2) is None


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def test_cut_off_on_every_row_logs_one_warning_without_model_names(tmp_path: Path) -> None:
    alias = "probe-alias-7f3"
    columns: list[ColumnConfigT] = [
        LLMStructuredColumnConfig(
            name=_COLUMN, prompt="Classify: {{ " + COL_TEXT + " }}", model_alias=alias, output_format=_Disposition
        )
    ]
    df = _inputs(3, bad={0, 1, 2})

    handler = _Records()
    library_logger = logging.getLogger("anonymizer")
    library_logger.addHandler(handler)
    try:
        result = _run_with_alias(tmp_path, df, columns=columns, alias=alias)
    finally:
        library_logger.removeHandler(handler)

    assert len(result.failed_records) == 3
    warnings = handler.messages
    unparsed = [message for message in warnings if "could not be parsed" in message]
    assert unparsed == [
        "All 3 record(s) in 'probe' failed because their model replies could not be parsed into the requested "
        "format; each is listed as a failed record."
    ]
    for message in warnings:
        assert alias not in message
        assert _MODEL not in message
        assert "stub" not in message


def _run_with_alias(tmp_path: Path, df: pd.DataFrame, *, columns: list[ColumnConfigT], alias: str) -> WorkflowRunResult:
    with stub_provider(_fail_marked_rows) as provider:
        data_designer = DataDesigner(
            artifact_path=tmp_path / "artifacts", model_providers=[provider], auto_configure_logging=False
        )
        return NddAdapter(data_designer).run_workflow(
            df,
            model_configs=[ModelConfig(alias=alias, model=_MODEL, provider="stub")],
            columns=columns,
            workflow_name="probe",
        )


@pytest.mark.parametrize(
    ("status", "message", "expected"),
    [(401, "invalid api key", "invalid or expired"), (404, "model not found", "could not be found")],
    ids=["auth", "not-found"],
)
@pytest.mark.parametrize("health_check", [True, False], ids=["health-check", "row"])
def test_provider_failure_on_a_single_row_still_fails_the_workflow(
    tmp_path: Path, status: int, message: str, expected: str, health_check: bool
) -> None:
    with pytest.raises(AnonymizerWorkflowError, match=expected):
        _run(tmp_path, lambda *_: (status, message, ""), _inputs(1, bad=set()), health_check=health_check)


def test_configuration_error_still_fails_the_workflow(tmp_path: Path) -> None:
    columns: list[ColumnConfigT] = [
        LLMStructuredColumnConfig(
            name=_COLUMN, prompt="Classify: {{ missing_column }}", model_alias="m", output_format=_Disposition
        )
    ]

    with pytest.raises(AnonymizerWorkflowError, match="Workflow failed"):
        _run(tmp_path, lambda *_: COMPLETE, _inputs(1, bad=set()), columns=columns)


def test_one_column_workflow_trips_the_early_shutdown_at_nine_all_failed_rows(tmp_path: Path) -> None:
    """This test workflow's limit: with one model column, DataDesigner's default early shutdown, which counts failed
    tasks rather than records, stops nine all-failed rows, so the run raises. The public detection path's limit is
    pinned in test_augmentation_response_format."""
    with pytest.raises(AnonymizerWorkflowError, match="early shutdown"):
        _run(tmp_path, _fail_marked_rows, _inputs(9, bad=set(range(9))))


def test_cut_off_on_every_row_of_a_large_batch_fails_each_row_without_early_shutdown(tmp_path: Path) -> None:
    df = _inputs(25, bad=set(range(25)))

    tagged, result = _run(tmp_path, _fail_marked_rows, df, run_config=RunConfig(disable_early_shutdown=True))

    assert sorted(_reasons_by_position(tagged, result)) == list(range(25))
    assert result.dataframe.empty


def test_all_dropped_caller_failure_requires_typed_cause_and_complete_matching_traces() -> None:
    message = (
        f"Generator failed for column '{COL_VALIDATION_DECISIONS}' during cell generation: {CALLER_VALIDATOR_RAISED}"
    )
    exc, builder = _all_rows_dropped([message, _UNPARSED_TRACE_ERROR])
    cell = DatasetGenerationError(message)
    exc.__cause__ = builder.first_non_retryable_error = cell
    cell.__cause__ = CallerValidatorError(CALLER_VALIDATOR_RAISED)
    first, second = builder.task_traces
    first["column"] = COL_VALIDATION_DECISIONS
    assert adapter._every_row_dropped(exc, builder, record_count=2, buffer_size=2) == (
        builder.task_traces,
        {adapter._CALLER_FAILED: 1, adapter._UNPARSED: 1},
    )
    builder.early_shutdown = True
    assert adapter._every_row_dropped(exc, builder, record_count=2, buffer_size=2) is None
    builder.early_shutdown = False
    first["column"] = _COLUMN
    assert adapter._every_row_dropped(exc, builder, record_count=2, buffer_size=2) is None
    first["column"] = COL_VALIDATION_DECISIONS
    first["error"] = message + " unrelated"
    assert adapter._every_row_dropped(exc, builder, record_count=2, buffer_size=2) is None
    first["error"] = message
    second["error"] = _AUTH_TRACE_ERROR
    assert adapter._every_row_dropped(exc, builder, record_count=2, buffer_size=2) is None
    second["error"] = _UNPARSED_TRACE_ERROR
    cell.__cause__ = CallerValidatorError("unknown marker")
    assert adapter._every_row_dropped(exc, builder, record_count=2, buffer_size=2) is None
    cell.__cause__ = RuntimeError(CALLER_VALIDATOR_RAISED)
    assert adapter._every_row_dropped(exc, builder, record_count=2, buffer_size=2) is None


def test_regex_cause_requires_an_unrecovered_cell_error() -> None:
    message = (
        f"Generator failed for column '{COL_REGEX_ENTITIES}' during cell generation: "
        "Regex validator 'private' failed for rule 'private' with ValueError."
    )
    cell = dict(column=COL_REGEX_ENTITIES, status="error", row_group=0, row_index=0, error=message)
    failures = adapter._missing_records(
        workflow_name="detect",
        record_ids=list("abcdefg"),
        surviving_positions=set(),
        buffer_size=2,
        task_traces=[
            cell,
            dict(cell, row_index=1, error=message + " private"),
            dict(cell, row_group=1, row_index=None),
            dict(cell, row_group=2),
            dict(cell, row_group=2, status="ok"),
            dict(cell, row_group=2, row_index=1, column="other"),
            dict(cell, row_group=2, row_index=2),
        ],
    )
    assert [f.cause for f in failures] == ["regex_validator_raised"] + [None] * 6
    assert "private" not in repr(failures)
