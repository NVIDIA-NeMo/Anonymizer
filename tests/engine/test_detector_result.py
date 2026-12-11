# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ``DetectorResult`` contract at the ``Anonymizer`` seam: which detectors return it, how it is validated, and the
columns the engine renders from it for the later steps."""

from __future__ import annotations

import logging
from typing import Any, cast
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from anonymizer import DetectedSpan, DetectorResult, DetectorRow, InvalidDetectorResultError
from anonymizer.config.anonymizer_config import AnonymizerConfig, Rewrite, TextRecord, TextRecordsInput
from anonymizer.config.replace_strategies import Redact, Substitute
from anonymizer.config.rewrite import PrivacyGoal
from anonymizer.engine.constants import (
    COL_ANY_HIGH_LEAKED,
    COL_ENTITIES_BY_VALUE,
    COL_FINAL_ENTITIES,
    COL_LATENT_ENTITIES,
    COL_LEAKAGE_MASS,
    COL_RELEASED_OCCURRENCES,
    COL_REPLACEMENT_MAP,
    COL_REWRITTEN_TEXT,
    COL_SEED_DETECTION_RESULT,
    COL_TAG_NOTATION,
    COL_TAGGED_TEXT,
    COL_TEXT,
    COL_UTILITY_SCORE,
    COL_WEIGHTED_LEAKAGE_RATE,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.detection_workflow import EntityDetectionWorkflow, _builtin_row
from anonymizer.engine.detection.result import (
    DetectionFrame,
    _build_entities_by_value,
    render_detector_result,
    validate_detector_result,
)
from anonymizer.engine.ndd.adapter import FailedRecord, NddAdapter, WorkflowRunResult
from anonymizer.engine.ndd.model_loader import load_default_model_selection
from anonymizer.engine.replace.llm_replace_workflow import LlmReplaceWorkflow
from anonymizer.engine.rewrite.combined_rewrite_workflow import CombinedRewriteWorkflow
from anonymizer.engine.rewrite.rewrite_workflow import RewriteWorkflow
from anonymizer.engine.schemas import (
    AdmissionRoute,
    DetectionResult,
    LatentEntitySchema,
    Observation,
    SourceTextRef,
    SourceView,
)
from anonymizer.interface.anonymizer import Anonymizer
from anonymizer.interface.errors import AnonymizerWorkflowError
from tests.detector_results import builtin_stub
from tests.parity.harness import RECORDS, Case, scripted

TEXTS = {"a": "Alice lives in Paris.", "b": "Bob met Alice."}
DATA = TextRecordsInput(records=[TextRecord(id=i, text=t) for i, t in TEXTS.items()])


def _span(text: str, value: str, label: str) -> DetectedSpan:
    start = text.index(value)
    return DetectedSpan(start, start + len(value), label, value)


def _result(frame: pd.DataFrame, **_: object) -> DetectorResult:
    rows = []
    for record_id, text in zip(frame[RECORD_ID_COLUMN], frame[COL_TEXT]):
        spans = tuple(_span(text, v, "first_name") for v in ("Alice", "Bob") if v in text)
        rows.append(DetectorRow(record_id=record_id, spans=spans))
    return DetectorResult(rows=tuple(rows))


class _SpansOnly:
    def __init__(self) -> None:
        self.frames: list[pd.DataFrame] = []

    def run(self, dataframe: pd.DataFrame, **_: object) -> DetectorResult:
        self.frames.append(dataframe)
        return _result(dataframe)


def _frame_of(frame: pd.DataFrame, **_: object) -> DetectionFrame:
    out = frame.copy()
    out[COL_FINAL_ENTITIES] = [{"entities": []} for _ in range(len(out))]
    out[COL_ENTITIES_BY_VALUE] = [{"entities_by_value": []} for _ in range(len(out))]
    return DetectionFrame(out, [], tuple(range(len(out))))


class _Subclass(EntityDetectionWorkflow):
    def run(self, dataframe: pd.DataFrame, **_: object) -> Any:
        return _frame_of(dataframe)


def _spec_mock() -> Mock:
    detector = Mock(spec=EntityDetectionWorkflow)
    detector.run.side_effect = _frame_of
    return detector


# --- which detectors return a frame -----------------------------------------------------------------------------------


def test_an_explicitly_passed_built_in_workflow_returns_its_frame() -> None:
    """Built-in means the class itself, passed or defaulted: its frame is accepted and its records released."""
    result = Anonymizer(detection_workflow=builtin_stub(_frame_of)).run(
        config=AnonymizerConfig(replace=Redact()), data=DATA
    )
    assert result.failed_records == []
    assert list(result.dataframe["text_replaced"]) == list(TEXTS.values())


def test_a_built_in_subclass_that_inherits_run_completes() -> None:
    """A subclass of the built-in workflow that changes nothing inherits ``run``, which returns the result every
    detector returns: with the models scripted, it releases what the built-in class itself releases."""

    class Sub(EntityDetectionWorkflow):
        pass

    data = TextRecordsInput(records=[TextRecord(id=i, text=t) for i, t in RECORDS])
    with scripted(Case("subclass", lambda: AnonymizerConfig(replace=Redact()))):
        base = Anonymizer()
        expected = base.run(config=AnonymizerConfig(replace=Redact()), data=data)
        result = Anonymizer(detection_workflow=Sub(adapter=base._adapter)).run(
            config=AnonymizerConfig(replace=Redact()), data=data
        )
    assert result.failed_records == expected.failed_records
    assert list(result.dataframe["text_replaced"]) == list(expected.dataframe["text_replaced"])
    assert list(result.dataframe["text_replaced"]) != list(result.dataframe["text"])


@pytest.mark.parametrize("make", [_Subclass, _spec_mock], ids=["subclass", "spec-mock"])
def test_a_subclass_or_spec_mock_returning_a_frame_raises(make: Any) -> None:
    detector = make() if make is _spec_mock else make(adapter=Mock())
    with pytest.raises(InvalidDetectorResultError, match="return a DetectorResult"):
        Anonymizer(detection_workflow=detector).run(config=AnonymizerConfig(replace=Redact()), data=DATA)


# --- validation -------------------------------------------------------------------------------------------------------


def _span_with(**fields: Any) -> DetectedSpan:
    """A span with ``fields`` replaced, typed or not: the validator, not the type checker, must reject a bad one."""
    values: dict[str, Any] = {"start": 0, "end": 5, "label": "first_name", "value": "Alice", **fields}
    return DetectedSpan(**values)


def _source() -> pd.DataFrame:
    return pd.DataFrame({COL_TEXT: list(TEXTS.values()), RECORD_ID_COLUMN: list(TEXTS)})


@pytest.mark.parametrize(
    "result",
    [
        DetectorResult(rows=(DetectorRow("zz"),)),
        DetectorResult(rows=(DetectorRow("a"), DetectorRow("a"))),
        DetectorResult(rows=(DetectorRow("a"),), failed=(FailedRecord("a", "detect", "x"),)),
        DetectorResult(failed=(FailedRecord("0", "detect", "x"),)),
        DetectorResult(rows=(DetectorRow("a", extra_values=(("Alice", ""),)),)),
        DetectorResult(rows=(DetectorRow("a", spans=(_span_with(label=None),)),)),
        DetectorResult(rows=(DetectorRow("a", spans=(_span_with(value=5),)),)),
        DetectorResult(rows=(DetectorRow("a", spans=(_span_with(start=0.0),)),)),
        DetectorResult(rows=(DetectorRow("a", spans=(_span_with(score="high"),)),)),
        DetectorResult(rows=(DetectorRow("a", spans=(_span_with(source=None),)),)),
        DetectorResult(rows=(DetectorRow("a", latent=cast(Any, ({"value": "Paris"},))),)),
        DetectorResult(failed=(FailedRecord("a", "detect", cast(Any, None)),)),
    ],
    ids=[
        "unknown-id",
        "repeated-id",
        "answered-and-failed",
        "failure-without-an-input-id",
        "unlabelled-extra",
        "null-label",
        "non-text-value",
        "float-offset",
        "text-score",
        "null-source",
        "latent-dict",
        "null-reason",
    ],
)
def test_a_result_that_cannot_be_placed_is_a_batch_error(result: DetectorResult) -> None:
    with pytest.raises(InvalidDetectorResultError):
        validate_detector_result(_source(), result)


def test_a_record_neither_answered_nor_failed_fails_with_dropped_output() -> None:
    rendered = render_detector_result(_source(), DetectorResult(rows=(DetectorRow("b"),)))
    assert rendered.failed_records == [FailedRecord("a", "detect", "dropped_output")]
    assert type(rendered.failed_records[0].reason) is str  # a plain string, not an enum member
    assert list(rendered.dataframe[RECORD_ID_COLUMN]) == ["b"]
    assert rendered.source_positions == (1,)


def test_the_rendered_frame_has_every_column_later_steps_read() -> None:
    """``tagged_text``, ``_tag_notation`` and ``_latent_entities`` are read by the rewrite generation and disposition
    stages; without them Substitute and Rewrite stop with a DataDesigner config error."""
    latent = LatentEntitySchema.model_validate(
        {
            "category": "latent_identifier",
            "label": "home_location",
            "value": "Paris",
            "confidence": "high",
            "evidence": ["lives in Paris"],
            "rationale": "The text states where the person lives, in plain words.",
        }
    )
    text = TEXTS["a"]
    row = DetectorRow(
        "a", spans=(_span(text, "Alice", "first_name"),), extra_values=(("Paris", "city"),), latent=(latent,)
    )
    rendered = render_detector_result(
        _source(), DetectorResult(rows=(row,), failed=(FailedRecord("b", "detect", "x"),))
    )
    cells = rendered.dataframe.iloc[0]
    assert cells[COL_TAG_NOTATION]
    assert "Alice" in cells[COL_TAGGED_TEXT] and cells[COL_TAGGED_TEXT] != text
    assert cells[COL_LATENT_ENTITIES]["latent_entities"][0]["value"] == "Paris"
    assert cells[COL_ENTITIES_BY_VALUE]["entities_by_value"] == [
        {"value": "Alice", "labels": ["first_name"]},
        {"value": "Paris", "labels": ["city"]},
    ]
    assert cells[COL_FINAL_ENTITIES]["entities"][0]["value"] == "Alice"


def test_the_rendered_frame_writes_entities_and_by_value_as_the_built_in_does() -> None:
    """Every detector's frame has the built-in's shape: each entity carries ``id`` ("{label}_{start}_{end}") first,
    the by-value view is sorted by value with sorted labels, and the detection columns follow the built-in's order."""
    text = TEXTS["a"]
    row = DetectorRow(
        "a",
        spans=(_span(text, "Paris", "city"), _span(text, "Alice", "first_name")),
        extra_values=(("Alice", "alias"),),
    )
    frame = render_detector_result(_source(), DetectorResult(rows=(row,), failed=(FailedRecord("b", "detect", "x"),)))
    cells = frame.dataframe.iloc[0]
    assert [list(e)[0] for e in cells[COL_FINAL_ENTITIES]["entities"]] == ["id", "id"]
    assert [e["id"] for e in cells[COL_FINAL_ENTITIES]["entities"]] == ["city_15_20", "first_name_0_5"]
    assert cells[COL_ENTITIES_BY_VALUE]["entities_by_value"] == [
        {"value": "Alice", "labels": ["alias", "first_name"]},
        {"value": "Paris", "labels": ["city"]},
    ]
    detection = [c for c in frame.dataframe.columns if c not in _source().columns]
    assert detection == [
        COL_TAG_NOTATION,
        COL_TAGGED_TEXT,
        COL_LATENT_ENTITIES,
        COL_FINAL_ENTITIES,
        COL_ENTITIES_BY_VALUE,
        COL_RELEASED_OCCURRENCES,
    ]


# --- a spans-only custom detector through Substitute and both Rewrite routes ------------------------------------------


def test_a_spans_only_detector_runs_through_substitute() -> None:
    def run_workflow(self: NddAdapter, df: pd.DataFrame, **_: Any) -> WorkflowRunResult:
        out = df.copy().reset_index(drop=True)
        pairs = (("Alice", "Carol"), ("Bob", "Dan"))
        out[COL_REPLACEMENT_MAP] = [
            {"replacements": [{"original": v, "label": "first_name", "synthetic": s} for v, s in pairs if v in t]}
            for t in out[COL_TEXT]
        ]
        return WorkflowRunResult(dataframe=out, failed_records=[], source_positions=tuple(range(len(out))))

    anonymizer = Anonymizer(detection_workflow=_SpansOnly())
    with patch.object(NddAdapter, "run_workflow", run_workflow):
        result = anonymizer.run(config=AnonymizerConfig(replace=Substitute()), data=DATA)
    assert result.failed_records == []
    assert list(result.dataframe["text_replaced"]) == ["Carol lives in Paris.", "Dan met Carol."]


@pytest.mark.parametrize("combined", [False, True], ids=["staged", "combined"])
def test_a_spans_only_detector_gives_rewrite_the_columns_it_reads(combined: bool) -> None:
    seen: list[pd.DataFrame] = []

    def capture(runner: Any) -> Any:
        def _produce(rows: Any, **options: Any) -> Any:
            def produce() -> None:
                seen.append(rows.frame.copy())
                rows.frame[COL_REWRITTEN_TEXT] = ["rewritten"] * len(rows.frame)
                for col in (COL_UTILITY_SCORE, COL_LEAKAGE_MASS, COL_WEIGHTED_LEAKAGE_RATE):
                    rows.frame[col] = 1.0 if col == COL_UTILITY_SCORE else 0.0
                rows.frame[COL_ANY_HIGH_LEAKED] = False

            return produce

        runner._produce = _produce
        return runner

    anonymizer = Anonymizer(
        detection_workflow=_SpansOnly(),
        rewrite_runner=capture(RewriteWorkflow(Mock())),
        combined_rewrite_runner=capture(CombinedRewriteWorkflow(Mock())),
    )
    goal = PrivacyGoal(protect="where each person lives", preserve="the events between people")
    result = anonymizer.run(
        config=AnonymizerConfig(rewrite=Rewrite(privacy_goal=goal, use_combined_graph=combined)), data=DATA
    )
    assert result.failed_records == []
    frame = seen[0]
    for column in (COL_TAGGED_TEXT, COL_TAG_NOTATION, COL_LATENT_ENTITIES, COL_ENTITIES_BY_VALUE):
        assert column in frame.columns and frame[column].notna().all(), column


# --- the detection log line counts the final entities -----------------------------------------------------------------


def test_the_detection_log_line_counts_a_custom_detectors_spans(caplog: pytest.LogCaptureFixture) -> None:
    """It counted ``_detected_entities`` only, so a custom detector always logged 0 entities."""
    anonymizer = Anonymizer(detection_workflow=_SpansOnly())
    with caplog.at_level(logging.INFO, logger="anonymizer"):
        anonymizer.run(config=AnonymizerConfig(replace=Redact()), data=DATA)
    assert "Detection complete — 3 entities found across 2 records" in caplog.text


@pytest.mark.parametrize("mode", ["replace", "rewrite"])
def test_a_record_left_out_of_a_reordered_partial_result_fails_once_as_dropped_output(mode: str) -> None:
    """Rows for C then A, for inputs A, B and C: B is reported exactly once, as ``dropped_output``, by its id."""
    data = TextRecordsInput(records=[TextRecord(id=i, text=f"{i} text") for i in ("A", "B", "C")])

    class Partial:
        def run(self, dataframe: pd.DataFrame, **_: object) -> DetectorResult:
            return DetectorResult(rows=(DetectorRow("C"), DetectorRow("A")))

    class Stub(RewriteWorkflow):
        def _produce(self, rows: Any, **options: Any) -> Any:
            def produce() -> None:
                rows.frame[COL_REWRITTEN_TEXT] = ["rewritten"] * len(rows.frame)

            return produce

    anonymizer = Anonymizer(detection_workflow=Partial(), rewrite_runner=Stub(Mock()))
    config = AnonymizerConfig(replace=Redact()) if mode == "replace" else AnonymizerConfig(rewrite=Rewrite())
    result = anonymizer.run(config=config, data=data)
    assert result.failed_records == [FailedRecord("B", "detect", "dropped_output")]
    assert sorted(result.dataframe["text"]) == ["A text", "C text"]


# --- identity: every row and failure carries its input record id ---------------------------------------------------


def _frame_without_ids(frame: pd.DataFrame, **_: object) -> DetectionFrame:
    return _frame_of(frame.drop(columns=[RECORD_ID_COLUMN]))


@pytest.mark.parametrize("mode", ["replace", "rewrite"])
def test_a_built_in_frame_without_ids_gets_the_input_id_at_each_placed_row(mode: str) -> None:
    """The released row carries the id of the input row it answers, not a generated or missing one."""

    class Stub(RewriteWorkflow):
        def _produce(self, rows: Any, **options: Any) -> Any:
            def produce() -> None:
                rows.frame[COL_REWRITTEN_TEXT] = ["rewritten"] * len(rows.frame)

            return produce

    anonymizer = Anonymizer(detection_workflow=builtin_stub(_frame_without_ids), rewrite_runner=Stub(Mock()))
    config = AnonymizerConfig(replace=Redact()) if mode == "replace" else AnonymizerConfig(rewrite=Rewrite())
    result = anonymizer.run(config=config, data=DATA)
    assert list(result.trace_dataframe[RECORD_ID_COLUMN]) == list(TEXTS)


def test_a_built_in_frame_whose_ids_disagree_with_its_positions_raises() -> None:
    def swapped(frame: pd.DataFrame, **_: object) -> DetectionFrame:
        result = _frame_of(frame)
        result.dataframe[RECORD_ID_COLUMN] = list(reversed(list(frame[RECORD_ID_COLUMN])))
        return result

    with pytest.raises(AnonymizerWorkflowError, match="disagree"):
        Anonymizer(detection_workflow=builtin_stub(swapped)).run(config=AnonymizerConfig(replace=Redact()), data=DATA)


def test_the_substitute_map_step_needs_the_record_id_column() -> None:
    """The second uuid5 generator is gone: a frame without ids is a wiring fault, not a reason to invent ids."""
    by_value = {"entities_by_value": [{"value": "Alice", "labels": ["first_name"]}]}
    frame = pd.DataFrame({COL_TEXT: ["Alice"], COL_ENTITIES_BY_VALUE: [by_value]})
    with pytest.raises(AnonymizerWorkflowError, match=RECORD_ID_COLUMN):
        LlmReplaceWorkflow(adapter=Mock()).generate_validated_maps(
            frame, model_configs=[], selected_models=load_default_model_selection().replace, instructions=None
        )


# --- values: a built-in detector's missed repeat in Replace -------------------------------------------------------


def _builtin_first_only(frame: pd.DataFrame, **_: object) -> DetectionFrame:
    """The built-in detector spanning only the first occurrence of "Bob" and "Alice"."""
    out = frame.copy()
    entities = []
    for text in out[COL_TEXT]:
        spans = []
        for value in ("Bob", "Alice"):
            if value in text:
                start = text.index(value)
                spans.append(
                    {"value": value, "label": "first_name", "start_position": start, "end_position": start + len(value)}
                )
        entities.append({"entities": spans})
    out[COL_FINAL_ENTITIES] = entities
    out[COL_ENTITIES_BY_VALUE] = [_build_entities_by_value(e) for e in entities]
    return DetectionFrame(out, [], tuple(range(len(out))))


REPEATS = TextRecordsInput(records=[TextRecord(id="r", text="Bob met Alice, then Bob and Alice left.")])


def test_a_built_in_run_adds_no_span_after_detection() -> None:
    """Built-in detection adds no span after detection: a repeat the stub never offered as a candidate was not judged,
    so the Replace row fails with ``unspanned_value`` rather than being spanned or released."""
    anonymizer = Anonymizer(detection_workflow=builtin_stub(_builtin_first_only))
    result = anonymizer.run(config=AnonymizerConfig(replace=Redact()), data=REPEATS)
    assert result.failed_records == [FailedRecord("r", "detect", "unspanned_value")]


@pytest.mark.parametrize("custom", [True, False], ids=["custom", "builtin"])
def test_a_released_occurrence_is_not_a_missed_repeat(custom: bool) -> None:
    """An occurrence the detector judged and released (``DetectorRow.released``) stays as written, and the row
    passes; the same row without the released ranges fails. Any detector may release, built-in or custom."""
    text = REPEATS.records[0].text
    second_bob, second_alice = text.index("Bob", 1), text.index("Alice", 9)
    released = ((second_bob, second_bob + 3), (second_alice, second_alice + 5))

    class Releasing:
        def run(self, dataframe: pd.DataFrame, **_: object) -> DetectorResult:
            rows = [
                DetectorRow(
                    record_id,
                    spans=(_span(t, "Bob", "first_name"), _span(t, "Alice", "first_name")),
                    released=released,
                )
                for record_id, t in zip(dataframe[RECORD_ID_COLUMN], dataframe[COL_TEXT])
            ]
            return DetectorResult(rows=tuple(rows))

    detector: Any = Releasing() if custom else builtin_stub(_builtin_first_only)
    if not custom:
        inner = detector.detect_frame.side_effect

        def with_released(frame: pd.DataFrame, **kwargs: object) -> DetectionFrame:
            out = inner(frame, **kwargs)
            out.dataframe[COL_SEED_DETECTION_RESULT] = [_seed_result(t, released) for t in out.dataframe[COL_TEXT]]
            return out

        detector.detect_frame.side_effect = with_released
    result = Anonymizer(detection_workflow=detector).run(config=AnonymizerConfig(replace=Redact()), data=REPEATS)
    assert result.failed_records == []
    assert result.dataframe["text_replaced"].iloc[0] == (
        "[REDACTED_FIRST_NAME] met [REDACTED_FIRST_NAME], then Bob and Alice left."
    )


def _seed_result(text: str, ranges: tuple[tuple[int, int], ...]) -> dict[str, object]:
    """A seed detection result cell holding one candidate observation per range."""
    ref = SourceTextRef(record_id="r", field_id=COL_TEXT)
    view = SourceView(source_text_ref=ref, start_position=0, end_position=len(text))
    observations = tuple(
        Observation(
            detection_result_id="d1",
            observation_id=f"o{i}",
            source_text_ref=ref,
            value=text[start:end],
            label="first_name",
            start_position=start,
            end_position=end,
            source_kind="initial_detector",
            source_instance="stub",
            admission_route=AdmissionRoute.llm_validation,
        )
        for i, (start, end) in enumerate(ranges, start=1)
    )
    result = DetectionResult(
        detection_result_id="d1",
        source_view=view,
        source_kind="initial_detector",
        source_instance="stub",
        observations=observations,
    )
    return result.model_dump(mode="json")


def test_the_built_in_row_releases_the_candidates_no_kept_span_covers() -> None:
    """``_builtin_row`` releases each candidate range outside every kept span, and none that a kept span contains."""
    text = "May met May in May."
    cells = pd.Series(
        {
            COL_FINAL_ENTITIES: {
                "entities": [{"value": "May", "label": "first_name", "start_position": 0, "end_position": 3}]
            },
            COL_SEED_DETECTION_RESULT: _seed_result(text, ((0, 3), (8, 11), (15, 18))),
        }
    )
    assert _builtin_row("r", cells).released == ((8, 11), (15, 18))
    assert _builtin_row("r", cells.drop(COL_SEED_DETECTION_RESULT)).released == ()


@pytest.mark.parametrize("released", [((3, 3),), ((-1, 2),), ((1,),), ((True, 2),)])
def test_a_malformed_released_range_is_rejected(released: Any) -> None:
    with pytest.raises(InvalidDetectorResultError, match="released range"):
        validate_detector_result(_source(), DetectorResult(rows=(DetectorRow("a", released=released),)))


def test_the_built_in_rewrite_view_is_the_view_of_its_final_entities() -> None:
    """In Rewrite the built-in detector adds no repeat span either, and the view the rewriter reads is exactly the
    view derived from the row's final entities."""
    seen: list[pd.DataFrame] = []

    class Stub(RewriteWorkflow):
        def _produce(self, rows: Any, **options: Any) -> Any:
            def produce() -> None:
                seen.append(rows.frame.copy())
                rows.frame[COL_REWRITTEN_TEXT] = ["rewritten"] * len(rows.frame)

            return produce

    anonymizer = Anonymizer(detection_workflow=builtin_stub(_builtin_first_only), rewrite_runner=Stub(Mock()))
    anonymizer.run(config=AnonymizerConfig(rewrite=Rewrite()), data=REPEATS)
    row = seen[0].iloc[0]
    assert row[COL_ENTITIES_BY_VALUE] == _build_entities_by_value(row[COL_FINAL_ENTITIES])
    assert not any(e.get("source") == "repeat" for e in row[COL_FINAL_ENTITIES]["entities"])


def test_a_malformed_span_raises_before_any_model_call() -> None:
    """A span with a null label used to reach the graph (and, in Rewrite, a model) before failing: it now raises."""

    class Malformed:
        def run(self, dataframe: pd.DataFrame, **_: object) -> DetectorResult:
            rows = [DetectorRow(i, spans=(_span_with(label=None),)) for i in dataframe[RECORD_ID_COLUMN]]
            return DetectorResult(rows=tuple(rows))

    adapter_calls: list[str] = []
    with patch.object(NddAdapter, "run_workflow", lambda *a, **k: adapter_calls.append("x")):
        with pytest.raises(InvalidDetectorResultError, match="malformed span"):
            Anonymizer(detection_workflow=Malformed()).run(config=AnonymizerConfig(rewrite=Rewrite()), data=DATA)
    assert adapter_calls == []


def _builtin_spans(*spans: tuple[str, str, int]) -> Any:
    """A built-in detector returning ``(value, label, nth occurrence)`` spans for every row."""

    def run(frame: pd.DataFrame, **_: object) -> DetectionFrame:
        out = frame.copy()
        entities = []
        for text in out[COL_TEXT]:
            found: list[dict[str, object]] = []
            for value, label, nth in spans:
                at = -1
                for _occurrence in range(nth + 1):
                    at = text.index(value, at + 1)
                start = at
                found.append(
                    {"value": value, "label": label, "start_position": start, "end_position": start + len(value)}
                )
            entities.append({"entities": found})
        out[COL_FINAL_ENTITIES] = entities
        out[COL_ENTITIES_BY_VALUE] = [_build_entities_by_value(e) for e in entities]
        return DetectionFrame(out, [], tuple(range(len(out))))

    return builtin_stub(run)


def test_a_built_in_repeat_that_crosses_a_kept_span_fails_when_unjudged() -> None:
    """The first "New York" crosses the kept span "York University". No span is added after detection, and an
    occurrence that was never a candidate is not released, so the Replace row fails."""
    data = TextRecordsInput(records=[TextRecord(id="r", text="New York University is in New York.")])
    detector = _builtin_spans(("York University", "organization", 0), ("New York", "city", 0))
    detector.detect_frame.side_effect = _shift_new_york(detector.detect_frame.side_effect)
    result = Anonymizer(detection_workflow=detector).run(config=AnonymizerConfig(replace=Redact()), data=data)
    assert result.failed_records == [FailedRecord("r", "detect", "unspanned_value")]


def test_a_built_in_case_variant_is_released_not_spanned() -> None:
    """A different spelling ("alice") was never a repeat candidate, so it is released as written."""
    data = TextRecordsInput(records=[TextRecord(id="r", text="Alice met alice.")])
    result = Anonymizer(detection_workflow=_builtin_spans(("Alice", "first_name", 0))).run(
        config=AnonymizerConfig(replace=Redact()), data=data
    )
    assert result.failed_records == []
    spans = result.dataframe["final_entities"].iloc[0]["entities"]
    assert [(e["value"], e["start_position"]) for e in spans] == [("Alice", 0)]


def _shift_new_york(run: Any) -> Any:
    """Move the "New York" span to the second occurrence (the first is inside "New York University")."""

    def shifted(frame: pd.DataFrame, **kwargs: object) -> DetectionFrame:
        result = run(frame, **kwargs)
        for cell in result.dataframe[COL_FINAL_ENTITIES]:
            for entity in cell["entities"]:
                if entity["value"] == "New York":
                    entity["start_position"], entity["end_position"] = 26, 34
        result.dataframe[COL_ENTITIES_BY_VALUE] = [
            _build_entities_by_value(c) for c in result.dataframe[COL_FINAL_ENTITIES]
        ]
        return result

    return shifted


@pytest.mark.parametrize(
    "result",
    [
        DetectorResult(rows=cast(Any, None)),
        DetectorResult(failed=cast(Any, 3)),
        DetectorResult(rows=cast(Any, (DetectorRow("a") for _ in range(1)))),
        DetectorResult(rows=(DetectorRow("a", spans=cast(Any, None)),)),
        DetectorResult(rows=(DetectorRow("a", extra_values=cast(Any, 1)),)),
        DetectorResult(rows=(DetectorRow("a", latent=cast(Any, iter(()))),)),
    ],
    ids=["rows-none", "failed-int", "rows-generator", "spans-none", "extra-int", "latent-iterator"],
)
def test_a_result_whose_collections_are_not_sequences_is_a_batch_error(result: DetectorResult) -> None:
    """Only tuples and lists are accepted: ``None`` or a number raised a plain ``TypeError``, and a generator would
    be consumed by validation and render nothing."""
    with pytest.raises(InvalidDetectorResultError, match="tuple or a list"):
        validate_detector_result(_source(), result)


SECRET = "MRN-QA-000001"


@pytest.mark.parametrize(
    "result",
    [
        DetectorResult(rows=(DetectorRow("a", spans=(_span_with(value=SECRET, score=cast(Any, "0.9")),)),)),
        DetectorResult(rows=(DetectorRow(SECRET),)),
        DetectorResult(failed=(FailedRecord(SECRET, "detect", "x"),)),
        DetectorResult(rows=(DetectorRow(SECRET, spans=cast(Any, {"x"})),)),
    ],
    ids=["malformed-span", "unknown-row-id", "unknown-failure-id", "unknown-id-and-bad-spans"],
)
def test_a_rejected_detector_result_does_not_print_record_values(result: DetectorResult) -> None:
    with pytest.raises(InvalidDetectorResultError) as raised:
        validate_detector_result(_source(), result)
    assert SECRET not in str(raised.value)


def test_latent_entity_and_text_record_errors_do_not_print_their_input() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError) as latent:
        LatentEntitySchema.model_validate({"value": SECRET, "label": "id", "category": "nope"})
    with pytest.raises(ValidationError) as record:
        TextRecordsInput.model_validate({"records": [{"id": "a", "text": [SECRET]}]})
    assert SECRET not in str(latent.value)
    assert SECRET not in str(record.value)


PRIVATE, PUBLIC = "QA-7410 is the password for Mira.", "QA-7410 is a printed example."


class _MutatingDetector:
    """Changes the frame it is given in place, then answers the private record by id with one span."""

    def __init__(self, mutate: str) -> None:
        self.mutate = mutate

    def run(self, dataframe: pd.DataFrame, **_: object) -> DetectorResult:
        if self.mutate == "sort":
            dataframe.sort_values(COL_TEXT, inplace=True, ignore_index=True)
        elif self.mutate == "drop":
            dataframe.drop(index=dataframe.index[dataframe[COL_TEXT] == PRIVATE], inplace=True)
        elif self.mutate == "duplicate":
            dataframe.loc[dataframe[COL_TEXT] == PUBLIC] = dataframe.loc[dataframe[COL_TEXT] == PRIVATE].to_numpy()
        rows = {
            record_id: DetectorRow(record_id, spans=(DetectedSpan(0, 7, "id", "QA-7410"),) if text == PRIVATE else ())
            for record_id, text in zip(dataframe[RECORD_ID_COLUMN], dataframe[COL_TEXT])
        }
        return DetectorResult(rows=tuple(rows.values()))


def _failures(result: Any) -> set[tuple[str, str, str]]:
    return {(f.record_id, str(f.step), str(f.reason)) for f in result.failed_records}


_DETECT_LOST = {
    "sort": set(),
    "drop": {("private", "detect", "dropped_output")},
    "duplicate": {("public", "detect", "dropped_output")},
}


@pytest.mark.parametrize("mutate", ["sort", "drop", "duplicate"])
def test_a_detector_that_changes_its_frame_cannot_move_results_between_records(mutate: str) -> None:
    data = TextRecordsInput(records=[TextRecord(id="private", text=PRIVATE), TextRecord(id="public", text=PUBLIC)])
    result = Anonymizer(detection_workflow=_MutatingDetector(mutate)).run(
        config=AnonymizerConfig(replace=Redact()), data=data
    )
    released = dict(zip(result.dataframe["id"], result.dataframe["text_replaced"]))
    expected = {"private": "[REDACTED_ID] is the password for Mira.", "public": PUBLIC}
    lost = _DETECT_LOST[mutate]
    assert _failures(result) == lost
    assert released == {i: t for i, t in expected.items() if i not in {r for r, _, _ in lost}}


def test_a_detector_that_reorders_its_frame_gives_rewrite_each_records_own_entities() -> None:
    seen: list[pd.DataFrame] = []

    class Stub(RewriteWorkflow):
        def _produce(self, rows: Any, **options: Any) -> Any:
            def produce() -> None:
                seen.append(rows.frame.copy())
                rows.frame[COL_REWRITTEN_TEXT] = ["rewritten"] * len(rows.frame)

            return produce

    data = TextRecordsInput(records=[TextRecord(id="private", text=PRIVATE), TextRecord(id="public", text=PUBLIC)])
    anonymizer = Anonymizer(detection_workflow=_MutatingDetector("sort"), rewrite_runner=Stub(Mock()))
    result = anonymizer.run(config=AnonymizerConfig(rewrite=Rewrite()), data=data)
    assert result.failed_records == []
    entities = {
        text: [e["value"] for e in final["entities"]]
        for text, final in zip(seen[0][COL_TEXT], seen[0][COL_FINAL_ENTITIES])
    }
    assert entities == {PRIVATE: ["QA-7410"]}  # a record without entities is not rewritten


@pytest.mark.parametrize("preview", [False, True], ids=["run", "preview"])
@pytest.mark.parametrize("mutate", ["sort", "drop", "duplicate"])
def test_a_map_workflow_that_changes_its_frame_cannot_move_maps_between_records(mutate: str, preview: bool) -> None:
    from anonymizer.engine.constants import COL_REPLACEMENT_MAP
    from anonymizer.engine.replace.llm_replace_workflow import LlmReplaceResult
    from anonymizer.engine.replace.replace_runner import ReplacementWorkflow

    synthetic = {PRIVATE: "PRIV-0001", PUBLIC: "PUB-0002"}

    class Detector:
        def run(self, dataframe: pd.DataFrame, **_: object) -> DetectorResult:
            spans = (DetectedSpan(0, 7, "id", "QA-7410"),)
            return DetectorResult(rows=tuple(DetectorRow(i, spans) for i in dataframe[RECORD_ID_COLUMN]))

    class Maps(LlmReplaceWorkflow):
        def __init__(self) -> None:
            pass

        def generate_validated_maps(self, dataframe: pd.DataFrame, **_: Any) -> LlmReplaceResult:
            _MutatingDetector(mutate).run(dataframe)
            out = dataframe.copy().reset_index(drop=True)
            out[COL_REPLACEMENT_MAP] = [
                {"replacements": [{"original": "QA-7410", "label": "id", "synthetic": synthetic[t]}]}
                for t in out[COL_TEXT]
            ]
            return LlmReplaceResult(dataframe=out, failed_records=[])

    data = TextRecordsInput(records=[TextRecord(id="private", text=PRIVATE), TextRecord(id="public", text=PUBLIC)])
    anonymizer = Anonymizer(
        detection_workflow=Detector(),
        replace_runner=ReplacementWorkflow(llm_workflow=Maps()),
    )
    config = AnonymizerConfig(replace=Substitute())
    result = (
        anonymizer.preview(config=config, data=data, num_records=2)
        if preview
        else anonymizer.run(config=config, data=data)
    )
    released = dict(zip(result.dataframe["id"], result.dataframe["text_replaced"]))
    expected = {"private": "PRIV-0001 is the password for Mira.", "public": "PUB-0002 is a printed example."}
    lost = {"sort": set(), "drop": {"private"}, "duplicate": {"private", "public"}}[mutate]
    assert _failures(result) == {(i, "substitute-map", "dropped_output") for i in lost}
    assert released == {i: t for i, t in expected.items() if i not in lost}


class _DroppingRewrite(RewriteWorkflow):
    """Drops the private row from the frame it is given, in place, then rewrites the rest."""

    def run(self, dataframe: pd.DataFrame, **options: Any) -> Any:
        dataframe.drop(index=dataframe.index[dataframe[COL_TEXT] == PRIVATE], inplace=True)
        return super().run(dataframe, **options)

    def _produce(self, rows: Any, **options: Any) -> Any:
        def produce() -> None:
            rows.frame[COL_REWRITTEN_TEXT] = ["rewritten"] * len(rows.frame)

        return produce


@pytest.mark.parametrize("mode", ["replace", "rewrite"])
def test_a_runner_that_drops_a_row_in_place_fails_that_record(mode: str) -> None:
    from anonymizer.engine.replace.replace_runner import ReplacementWorkflow

    class DroppingReplace(ReplacementWorkflow):
        def run(self, dataframe: pd.DataFrame, **kwargs: Any) -> Any:
            dataframe.drop(index=dataframe.index[dataframe[COL_TEXT] == PRIVATE], inplace=True)
            return super().run(dataframe, **kwargs)

    data = TextRecordsInput(records=[TextRecord(id="private", text=PRIVATE), TextRecord(id="public", text=PUBLIC)])
    detector = _MutatingDetector("none")
    if mode == "replace":
        anonymizer = Anonymizer(detection_workflow=detector, replace_runner=DroppingReplace())
        config = AnonymizerConfig(replace=Redact())
    else:
        anonymizer = Anonymizer(detection_workflow=detector, rewrite_runner=_DroppingRewrite(Mock()))
        config = AnonymizerConfig(rewrite=Rewrite())
    result = anonymizer.run(config=config, data=data)
    assert _failures(result) == {("private", mode, "unplaced_output")}
    assert result.dataframe["id"].tolist() == ["public"]


def test_detector_result_constructor_takes_only_rows_and_failed() -> None:
    import inspect

    assert list(inspect.signature(DetectorResult).parameters) == ["rows", "failed"]


def test_a_detected_span_converts_to_its_entity_and_standoff() -> None:
    span = DetectedSpan(0, 5, "first_name", "Alice", score=0.5, source="custom")
    assert span._to_entity() == {
        "id": "first_name_0_5",
        "value": "Alice",
        "label": "first_name",
        "start_position": 0,
        "end_position": 5,
        "score": 0.5,
        "source": "custom",
    }
    standoff = span._to_standoff("e0")
    assert (standoff.entity_id, standoff.value, standoff.label, standoff.start_position, standoff.end_position) == (
        "e0",
        "Alice",
        "first_name",
        0,
        5,
    )
    assert (standoff.score, standoff.source) == (0.5, "custom")
