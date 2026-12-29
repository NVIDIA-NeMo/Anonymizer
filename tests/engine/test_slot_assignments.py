# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``LlmReplaceWorkflow.generate_slot_assignments``: the per-slot, alias-addressed map request.

Every model answer is scripted by a stubbed adapter, which answers each row by reading the aliases the row's request
lists. Substitute's record mode calls this method from its map step.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from typing import Any
from unittest.mock import Mock

import pandas as pd
import pytest
from data_designer.config.column_configs import LLMStructuredColumnConfig
from data_designer.config.models import ModelConfig
from data_designer.engine.processing.ginja.environment import UserTemplateSandboxEnvironment
from jinja2 import Environment

from anonymizer.config.models import ReplaceModelSelection, RewriteModelSelection
from anonymizer.config.rewrite import EvaluationCriteria, PrivacyGoal
from anonymizer.engine.constants import (
    COL_ENTITIES_BY_VALUE,
    COL_ENTITIES_FOR_REPLACE,
    COL_REPLACEMENT_MAP,
    COL_REPLACEMENT_MAP_RAW,
    COL_REPLACEMENT_RETRY_CONTEXT,
    COL_SLOT_REQUEST_ATTEMPT,
    COL_SLOTS_FOR_REPLACE,
    COL_TAGGED_TEXT,
    COL_TEXT,
)
from anonymizer.engine.errors import AnonymizerWorkflowError
from anonymizer.engine.graph_core.session import BY_VALUE, SessionMode, SessionView
from anonymizer.engine.graph_core.span import Span
from anonymizer.engine.ndd.adapter import RECORD_ID_COLUMN, FailedRecord, WorkflowRunResult
from anonymizer.engine.ndd.prompt_size import rendered_prompt_chars
from anonymizer.engine.protection_policy import FailureStep
from anonymizer.engine.replace import llm_replace_workflow
from anonymizer.engine.replace.llm_replace_workflow import (
    _ENTITY_HEADING,
    _ENTITY_LINE,
    _SLOT_HEADING,
    _SLOT_LINE,
    LlmReplaceWorkflow,
    SlotAssignmentResult,
    _get_replacement_mapping_prompt,
)
from anonymizer.engine.replace.occurrence_plan import bind, build_request
from anonymizer.engine.rewrite.combined_rewrite_workflow import CombinedRewriteWorkflow
from anonymizer.engine.schemas.replace import SlotReplacement, SlotReplacementMap
from anonymizer.graph import Datum, GraphScope, Mention

FN = "first_name"
NAMES = {"Alice": "Maya", "Bob": "Noah", "Carol": "Iris", "Dan": "Omar"}
DROP = object()  # a scripted answer that drops the row from the workflow output

Answer = Callable[[int, pd.Series], object]  # (call index, request row) -> the row's map cell, or DROP


class _Adapter:
    """A stub ``run_workflow``: each call's rows are answered by ``answer``; frames and column configs are kept."""

    def __init__(self, answer: Answer, *, failed: Sequence[Sequence[FailedRecord]] = (), raise_on: int = -1) -> None:
        self.answer = answer
        self.failed = failed
        self.raise_on = raise_on
        self.frames: list[pd.DataFrame] = []
        self.columns: list[LLMStructuredColumnConfig] = []
        self.previews: list[int | None] = []

    def __call__(
        self,
        frame: pd.DataFrame,
        *,
        columns: list[LLMStructuredColumnConfig],
        preview_num_records: int | None,
        **_: Any,
    ) -> WorkflowRunResult:
        call = len(self.frames)
        self.frames.append(frame.copy(deep=True))
        self.columns.append(columns[0])
        self.previews.append(preview_num_records)
        if call == self.raise_on:
            raise AnonymizerWorkflowError("scripted workflow failure")
        cells = [self.answer(call, frame.iloc[i]) for i in range(len(frame))]
        keep = [i for i, cell in enumerate(cells) if cell is not DROP]
        output = frame.iloc[keep].copy().reset_index(drop=True)
        output[COL_REPLACEMENT_MAP] = pd.Series([cells[i] for i in keep], dtype=object)
        failed = list(self.failed[call]) if call < len(self.failed) else []
        return WorkflowRunResult(dataframe=output, failed_records=failed)


def _by_alias(names: dict[str, str] = NAMES, *, skip: Sequence[str] = (), extra: Sequence[dict] = ()) -> Answer:
    """Answer every listed alias by id with ``names[shown spelling]``, except the spellings in ``skip``."""

    def answer(_: int, row: pd.Series) -> object:
        items = [
            {"id": line["id"], "synthetic": names[line["value"]]}
            for line in row[COL_SLOTS_FOR_REPLACE]
            if line["value"] not in skip
        ]
        return {"replacements": [*items, *extra]}

    return answer


def _per_call(*answers: Answer) -> Answer:
    return lambda call, row: answers[call](call, row)


def _records(
    *records: tuple[str, str, Sequence[str]],
) -> tuple[pd.DataFrame, tuple[Datum, ...], list[Mention]]:
    """One row and target per ``(record id, text, marked words)``; each word is a ``first_name`` mention, found left
    to right."""
    scope = GraphScope()
    targets: list[Datum] = []
    mentions: list[Mention] = []
    for _, text, words in records:
        datum = scope.datum(text)
        targets.append(datum)
        cursor = 0
        for word in words:
            start = text.index(word, cursor)
            mentions.append(Mention(datum, Span(start, start + len(word)), FN))
            cursor = start + len(word)
    frame = pd.DataFrame(
        {
            RECORD_ID_COLUMN: [r[0] for r in records],
            COL_TEXT: [r[1] for r in records],
            COL_TAGGED_TEXT: [r[1] for r in records],
        }
    )
    return frame, tuple(targets), mentions


def _run(
    adapter: _Adapter,
    records: tuple[pd.DataFrame, tuple[Datum, ...], list[Mention]],
    model_configs: list[ModelConfig],
    selection: ReplaceModelSelection,
    **kwargs: Any,
) -> SlotAssignmentResult:
    frame, targets, mentions = records
    stub = Mock()
    stub.run_workflow.side_effect = adapter
    return LlmReplaceWorkflow(adapter=stub).generate_slot_assignments(
        frame, targets=targets, mentions=mentions, model_configs=model_configs, selected_models=selection, **kwargs
    )


def _answers(result: SlotAssignmentResult) -> list[dict[str, str]]:
    return [dict(answers) for _, answers in result.answered]


def _shown(result: SlotAssignmentResult) -> list[dict[str, str]]:
    return [{alias: entry[2] for alias, entry in request.entries.items()} for request, _ in result.answered]


TWO = (("r1", "Alice met Bob. Alice left.", ["Alice", "Bob", "Alice"]), ("r2", "Carol saw Dan.", ["Carol", "Dan"]))


def test_slot_schema_requires_a_non_empty_id_and_synthetic() -> None:
    assert SlotReplacement(id="c1", synthetic="Maya").original is None
    assert SlotReplacementMap.model_json_schema()["$defs"]["SlotReplacement"]["required"] == ["id", "synthetic"]
    for bad in ({"synthetic": "Maya"}, {"id": "", "synthetic": "Maya"}, {"id": "c1", "synthetic": " "}):
        with pytest.raises(ValueError):
            SlotReplacement.model_validate(bad)


def test_a_full_answer_binds_every_alias_in_one_call(
    stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    adapter = _Adapter(_by_alias())
    result = _run(adapter, _records(*TWO), stub_model_configs, stub_replace_model_selection)

    assert len(adapter.frames) == 1
    assert adapter.columns[0].output_format == SlotReplacementMap.model_json_schema()
    assert adapter.frames[0][COL_SLOTS_FOR_REPLACE].tolist() == [
        [{"id": "c1", "value": "Alice", "labels_str": FN}, {"id": "c2", "value": "Bob", "labels_str": FN}],
        [{"id": "c1", "value": "Carol", "labels_str": FN}, {"id": "c2", "value": "Dan", "labels_str": FN}],
    ]
    assert result.failed_records == []
    assert _answers(result) == [{"c1": "Maya", "c2": "Noah"}, {"c1": "Iris", "c2": "Omar"}]
    assert [len(request.entries["c1"][1]) for request, _ in result.answered] == [2, 1]  # both Alice mentions
    assert result.problem_counts == {}


def test_a_missing_alias_is_retried_once_with_accepted_answers_as_context(
    stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    adapter = _Adapter(_per_call(_by_alias(skip=["Bob"]), _by_alias()))
    result = _run(adapter, _records(*TWO), stub_model_configs, stub_replace_model_selection)

    assert len(adapter.frames) == 2
    retry = adapter.frames[1]
    assert retry[RECORD_ID_COLUMN].tolist() == ["r1"]
    assert retry[COL_SLOT_REQUEST_ATTEMPT].tolist() == [1]
    assert retry[COL_SLOTS_FOR_REPLACE].tolist() == [[{"id": "c2", "value": "Bob", "labels_str": FN}]]
    assert json.loads(retry[COL_REPLACEMENT_RETRY_CONTEXT].iloc[0]) == {
        "replacements": [{"original": "Alice", "labels": [FN], "synthetic": "Maya"}]
    }
    assert [column.prompt for column in adapter.columns] == [_slot_prompt(retry=False), _slot_prompt(retry=True)]
    assert result.failed_records == []
    assert _answers(result) == [{"c1": "Maya", "c2": "Noah"}, {"c1": "Iris", "c2": "Omar"}]
    assert result.problem_counts == {"missing": 1}


def test_an_alias_still_missing_after_the_retry_fails_its_record_at_map_generation(
    stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    adapter = _Adapter(_by_alias(skip=["Bob"]))
    result = _run(adapter, _records(*TWO), stub_model_configs, stub_replace_model_selection)

    assert len(adapter.frames) == 2
    assert [(f.record_id, f.step) for f in result.failed_records] == [("r1", FailureStep.REPLACE_MAP_GENERATION)]
    assert "1 requested slot(s)" in result.failed_records[0].reason
    for secret in ("Alice", "Bob", "Maya"):
        assert secret not in result.failed_records[0].reason
    assert result.source_positions == (1,)
    assert result.dataframe[RECORD_ID_COLUMN].tolist() == ["r2"]
    assert _answers(result) == [{"c1": "Iris", "c2": "Omar"}]


def test_an_unknown_alias_is_counted_and_ignored(
    stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    adapter = _Adapter(_by_alias(extra=[{"id": "c9", "synthetic": "Zed"}]))
    result = _run(adapter, _records(*TWO), stub_model_configs, stub_replace_model_selection)

    assert len(adapter.frames) == 1
    assert result.failed_records == []
    assert _answers(result) == [{"c1": "Maya", "c2": "Noah"}, {"c1": "Iris", "c2": "Omar"}]
    assert result.problem_counts == {"unknown_alias": 2}


@pytest.mark.parametrize(
    ("retry_fills", "first_answer"),
    [(True, True), (False, True), (False, False)],
    ids=["retry-fills", "retry-repeats", "retry-repeats-first-answer-off"],
)
def test_a_duplicate_alias_with_different_synthetics_goes_to_the_retry(
    retry_fills: bool,
    first_answer: bool,
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A duplicate goes to the one retry. One the retry resolves binds; one that survives it takes its first answer,
    in response order, and is counted, unless ``SURVIVING_DUPLICATE_TAKES_FIRST_ANSWER`` is off, when the record
    fails. The log line gives counts only."""
    monkeypatch.setattr(llm_replace_workflow, "SURVIVING_DUPLICATE_TAKES_FIRST_ANSWER", first_answer)
    duplicate = _by_alias(extra=[{"id": "c2", "synthetic": "Other"}])

    def first(call: int, row: pd.Series) -> object:
        return duplicate(call, row) if row[RECORD_ID_COLUMN] == "r1" else _by_alias()(call, row)

    def retry(call: int, row: pd.Series) -> object:
        return _by_alias()(call, row) if retry_fills else duplicate(call, row)

    adapter = _Adapter(_per_call(first, retry))
    with caplog.at_level(logging.WARNING, logger="anonymizer"):
        result = _run(adapter, _records(*TWO), stub_model_configs, stub_replace_model_selection)

    assert len(adapter.frames) == 2
    assert adapter.frames[1][COL_SLOTS_FOR_REPLACE].tolist() == [[{"id": "c2", "value": "Bob", "labels_str": FN}]]
    if retry_fills:
        assert result.failed_records == []
        assert _answers(result)[0] == {"c1": "Maya", "c2": "Noah"}
        assert result.problem_counts == {"duplicate": 1}
    elif first_answer:
        assert result.failed_records == []
        assert _answers(result)[0] == {"c1": "Maya", "c2": "Noah"}  # the first of Noah and Other
        assert result.problem_counts == {"duplicate": 2, "duplicate_first_answer": 1}
        assert "took the first answer for 1 slot(s) in 1 record(s)" in caplog.text
    else:
        assert [(f.record_id, f.step) for f in result.failed_records] == [("r1", FailureStep.REPLACE_MAP_GENERATION)]
        assert "duplicate=1" in result.failed_records[0].reason
        assert result.problem_counts == {"duplicate": 2}
    for value in ("Alice", "Bob", "Maya", "Noah", "Other"):
        assert value not in caplog.text


def test_a_stale_response_is_unanswered_and_retried(
    stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    """A row that comes back carrying another attempt's marker binds nothing: every alias of it is retried."""

    class _Stale(_Adapter):
        def __call__(self, frame: pd.DataFrame, **kwargs: Any) -> WorkflowRunResult:
            result = super().__call__(frame, **kwargs)
            if len(self.frames) == 1:
                result.dataframe.loc[result.dataframe[RECORD_ID_COLUMN] == "r1", COL_SLOT_REQUEST_ATTEMPT] = 1
            return result

    adapter = _Stale(_by_alias())
    result = _run(adapter, _records(*TWO), stub_model_configs, stub_replace_model_selection)

    assert len(adapter.frames) == 2
    assert adapter.frames[1][COL_SLOTS_FOR_REPLACE].tolist() == [
        [{"id": "c1", "value": "Alice", "labels_str": FN}, {"id": "c2", "value": "Bob", "labels_str": FN}]
    ]
    assert json.loads(adapter.frames[1][COL_REPLACEMENT_RETRY_CONTEXT].iloc[0]) == {"replacements": []}
    assert result.failed_records == []
    assert _answers(result) == [{"c1": "Maya", "c2": "Noah"}, {"c1": "Iris", "c2": "Omar"}]
    assert result.problem_counts == {"stale": 1}


@pytest.mark.parametrize(
    "cell",
    [
        pytest.param({"replacements": "c1"}, id="non-list-replacements"),
        pytest.param({"replacements": ["c1", 7]}, id="non-mapping-items"),
        pytest.param({"replacements": [{"id": "c1"}, {"id": "c2", "synthetic": ""}]}, id="no-synthetic"),
        pytest.param(["c1"], id="non-mapping-cell"),
        pytest.param("{not json", id="unparseable-string"),
        pytest.param(None, id="null-cell"),
    ],
)
def test_a_malformed_response_ends_in_a_failed_record_not_an_exception(
    cell: object, stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    def answer(call: int, row: pd.Series) -> object:
        return cell if row[RECORD_ID_COLUMN] == "r1" else _by_alias()(call, row)

    adapter = _Adapter(answer)
    result = _run(adapter, _records(*TWO), stub_model_configs, stub_replace_model_selection)

    assert len(adapter.frames) == 2
    assert [(f.record_id, f.step) for f in result.failed_records] == [("r1", FailureStep.REPLACE_MAP_GENERATION)]
    assert "2 requested slot(s)" in result.failed_records[0].reason
    assert result.source_positions == (1,)


def test_a_json_string_cell_is_read_as_its_payload(
    stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    adapter = _Adapter(lambda call, row: json.dumps(_by_alias()(call, row)))
    result = _run(adapter, _records(*TWO), stub_model_configs, stub_replace_model_selection)

    assert result.failed_records == []
    assert _answers(result) == [{"c1": "Maya", "c2": "Noah"}, {"c1": "Iris", "c2": "Omar"}]


@pytest.mark.parametrize("reported", [False, True], ids=["unreported", "reported-by-adapter"])
def test_a_dropped_row_fails_once_and_is_not_retried(
    reported: bool, stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    def answer(call: int, row: pd.Series) -> object:
        return DROP if row[RECORD_ID_COLUMN] == "r1" else _by_alias()(call, row)

    adapter_failure = FailedRecord("r1", FailureStep.REPLACE_MAP_GENERATION, "dropped by the adapter")
    adapter = _Adapter(answer, failed=[[adapter_failure]] if reported else [])
    result = _run(adapter, _records(*TWO), stub_model_configs, stub_replace_model_selection)

    assert len(adapter.frames) == 1
    assert [(f.record_id, f.step) for f in result.failed_records] == [("r1", FailureStep.REPLACE_MAP_GENERATION)]
    expected = "dropped by the adapter" if reported else "Record missing from workflow output"
    assert result.failed_records[0].reason == expected
    assert result.source_positions == (1,)


def test_a_failed_retry_fails_only_the_retried_records(
    stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    adapter = _Adapter(_by_alias(skip=["Bob"]), raise_on=1)
    result = _run(adapter, _records(*TWO), stub_model_configs, stub_replace_model_selection)

    assert [(f.record_id, f.step) for f in result.failed_records] == [("r1", FailureStep.REPLACE_MAP_GENERATION)]
    assert "retry failed" in result.failed_records[0].reason
    assert result.source_positions == (1,)


def test_a_failed_first_attempt_raises(
    stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    with pytest.raises(AnonymizerWorkflowError):
        _run(_Adapter(_by_alias(), raise_on=0), _records(*TWO), stub_model_configs, stub_replace_model_selection)


def test_preview_requests_only_the_first_rows_with_slots(
    stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    records = _records(("r0", "Nobody here.", []), *TWO, ("r3", "Dan again.", ["Dan"]))
    adapter = _Adapter(_by_alias())
    result = _run(adapter, records, stub_model_configs, stub_replace_model_selection, preview_num_records=1)

    assert adapter.frames[0][RECORD_ID_COLUMN].tolist() == ["r1"]
    assert adapter.previews == [1]
    assert result.due_positions == frozenset({0, 1})
    assert result.source_positions == (0, 1)
    assert result.dataframe[RECORD_ID_COLUMN].tolist() == ["r0", "r1"]
    assert _answers(result) == [{}, {"c1": "Maya", "c2": "Noah"}]
    assert result.failed_records == []


def test_source_positions_and_placeholder_counts_line_up_with_the_kept_rows(
    stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    records = _records(("r0", "Nobody here.", []), *TWO, ("r3", "Dan again.", ["Dan"]))
    frame, targets, _ = records
    adapter = _Adapter(_per_call(_by_alias(skip=["Bob"]), _by_alias(skip=["Bob"])))
    result = _run(adapter, records, stub_model_configs, stub_replace_model_selection)

    assert result.source_positions == (0, 2, 3)
    assert result.due_positions == frozenset({0, 1, 2, 3})
    assert result.dataframe[RECORD_ID_COLUMN].tolist() == [frame[RECORD_ID_COLUMN].iloc[p] for p in (0, 2, 3)]
    assert [request.target for request, _ in result.answered] == [targets[p] for p in (0, 2, 3)]
    assert [request.attempt for request, _ in result.answered] == [0, 0, 0]
    assert _shown(result) == [{}, {"c1": "Carol", "c2": "Dan"}, {"c1": "Dan"}]
    assert result.placeholder_counts == {}  # none is minted here: the route's map step mints placeholders
    assert result.decisions == ()
    assert set(result.dataframe.columns) == set(frame.columns)


def test_no_call_is_made_when_no_row_has_a_slot(
    stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    adapter = _Adapter(_by_alias())
    result = _run(adapter, _records(("r0", "Nobody here.", [])), stub_model_configs, stub_replace_model_selection)

    assert adapter.frames == []
    assert result.source_positions == (0,)
    assert _answers(result) == [{}]


def test_targets_must_match_the_rows(
    stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    frame, targets, mentions = _records(*TWO)
    with pytest.raises(ValueError, match="targets"):
        _run(_Adapter(_by_alias()), (frame, targets[:1], mentions), stub_model_configs, stub_replace_model_selection)


def _slot_prompt(*, retry: bool, instructions: str | None = None) -> str:
    """The per-slot prompt template, from the pair request's builder with the per-slot parameters."""
    return _get_replacement_mapping_prompt(
        entities_column=COL_SLOTS_FOR_REPLACE,
        instructions=instructions,
        retry=retry,
        entity_heading=_SLOT_HEADING,
        entity_line=_SLOT_LINE,
    )


def _line(template: str, entity: dict[str, Any]) -> str:
    """One entity line, rendered from the line parameter the builder was given."""
    return Environment().from_string(template).render(entity=entity)


def _user_prompt(config: LLMStructuredColumnConfig, cells: pd.Series) -> list[str]:
    """``config``'s prompt rendered by DataDesigner's prompt environment over ``cells``, as lines."""
    record = {column: cells[column] for column in config.required_columns}
    env = UserTemplateSandboxEnvironment(allowed_references=list(record))
    env.validate_template(config.prompt)
    return env.render_template(config.prompt, record).splitlines()


def test_the_alias_prompt_differs_from_the_pair_prompt_only_in_the_heading_and_entity_lines(
    stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    records = _records(("r1", "Alice met Bob.", ["Alice", "Bob"]))
    frame = records[0].assign(
        **{
            COL_ENTITIES_BY_VALUE: [
                {"entities_by_value": [{"value": "Alice", "labels": [FN]}, {"value": "Bob", "labels": [FN]}]}
            ]
        }
    )
    pair = _Adapter(lambda call, row: {"replacements": []})
    stub = Mock()
    stub.run_workflow.side_effect = pair
    LlmReplaceWorkflow(adapter=stub).generate_validated_maps(
        frame, model_configs=stub_model_configs, selected_models=stub_replace_model_selection
    )
    alias = _Adapter(_by_alias())
    _run(alias, records, stub_model_configs, stub_replace_model_selection)

    before = _user_prompt(pair.columns[0], pair.frames[0].iloc[0])
    after = _user_prompt(alias.columns[0], alias.frames[0].iloc[0])
    assert len(before) == len(after)
    changed = [(a, b) for a, b in zip(before, after) if a != b]
    entities = [pair.frames[0][COL_ENTITIES_FOR_REPLACE].iloc[0], alias.frames[0][COL_SLOTS_FOR_REPLACE].iloc[0]]
    assert changed == [
        (_ENTITY_HEADING, _SLOT_HEADING),
        *((_line(_ENTITY_LINE, a), _line(_SLOT_LINE, b)) for a, b in zip(*entities, strict=True)),
    ]


def _held_bob(records: tuple[pd.DataFrame, tuple[Datum, ...], list[Mention]]) -> dict[str, Any]:
    """Session-scope bindings and a view that already holds Bob's by-value slot."""
    view = SessionView(SessionMode(stable_replacements=True), 1, {(BY_VALUE, "", "bob"): "Zane"})
    return {"bindings": bind(records[2], (), "session"), "view": view}


def test_a_held_slot_keeps_its_line_in_the_prompt(
    stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    records = _records(*TWO)
    adapter = _Adapter(_by_alias())
    result = _run(adapter, records, stub_model_configs, stub_replace_model_selection, **_held_bob(records))

    assert adapter.frames[0][COL_SLOTS_FOR_REPLACE].iloc[0] == [
        {"id": "c1", "value": "Alice", "labels_str": FN},
        {"id": "c2", "value": "Bob", "labels_str": FN},
    ]
    held_line = adapter.frames[0][COL_SLOTS_FOR_REPLACE].iloc[0][1]
    assert _line(_SLOT_LINE, held_line) in _user_prompt(adapter.columns[0], adapter.frames[0].iloc[0])
    assert [request.held for request, _ in result.answered] == [frozenset({"c2"}), frozenset()]
    assert _answers(result)[0] == {"c1": "Maya", "c2": "Noah"}  # an answer for a held slot is still kept


def test_a_missing_answer_for_a_held_slot_is_not_retried_and_does_not_fail(
    stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    records = _records(*TWO)
    adapter = _Adapter(_by_alias(skip=["Bob"]))
    result = _run(adapter, records, stub_model_configs, stub_replace_model_selection, **_held_bob(records))

    assert len(adapter.frames) == 1
    assert result.failed_records == []
    assert result.source_positions == (0, 1)
    assert _answers(result) == [{"c1": "Maya"}, {"c1": "Iris", "c2": "Omar"}]


@pytest.mark.parametrize("answer_held", [False, True], ids=["held-unanswered", "held-duplicated"])
def test_a_held_alias_is_never_retried(
    answer_held: bool, stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    """Neither a stale response nor a duplicate answer sends a held alias to the retry."""
    records = _records(*TWO)
    extra = [{"id": "c2", "synthetic": "Other"}] if answer_held else []

    class _Stale(_Adapter):
        def __call__(self, frame: pd.DataFrame, **kwargs: Any) -> WorkflowRunResult:
            result = super().__call__(frame, **kwargs)
            if len(self.frames) == 1:
                result.dataframe.loc[result.dataframe[RECORD_ID_COLUMN] == "r1", COL_SLOT_REQUEST_ATTEMPT] = 1
            return result

    def answer(call: int, row: pd.Series) -> object:  # only r1's c2 (Bob) is held
        return _by_alias(extra=extra if row[RECORD_ID_COLUMN] == "r1" else [])(call, row)

    first = _Adapter(answer) if answer_held else _Stale(answer)
    result = _run(first, records, stub_model_configs, stub_replace_model_selection, **_held_bob(records))

    if answer_held:  # Bob's held alias answered twice, differently: no retry, no failure
        assert len(first.frames) == 1
        assert _answers(result)[0] == {"c1": "Maya"}
    else:  # a stale row retries its non-held aliases only
        assert len(first.frames) == 2
        assert first.frames[1][COL_SLOTS_FOR_REPLACE].tolist() == [[{"id": "c1", "value": "Alice", "labels_str": FN}]]
        assert _answers(result)[0] == {"c1": "Maya"}
    assert result.failed_records == []


def test_a_duplicate_alias_with_the_same_synthetic_binds_without_a_retry(
    stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    adapter = _Adapter(_by_alias(extra=[{"id": "c2", "synthetic": "Noah"}]))
    result = _run(adapter, _records(TWO[0]), stub_model_configs, stub_replace_model_selection)

    assert len(adapter.frames) == 1
    assert result.failed_records == []
    assert _answers(result) == [{"c1": "Maya", "c2": "Noah"}]
    assert result.problem_counts == {}


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("instructions", [None, "Keep {{ braces }} as written."])
def test_the_builders_default_parameters_reproduce_its_call_without_them(retry: bool, instructions: str | None) -> None:
    """Today's callers pass no heading or line: their prompt equals the one built with the defaults named."""
    explicit = _get_replacement_mapping_prompt(
        entities_column=COL_ENTITIES_FOR_REPLACE,
        instructions=instructions,
        retry=retry,
        entity_heading=_ENTITY_HEADING,
        entity_line=_ENTITY_LINE,
    )
    assert (
        _get_replacement_mapping_prompt(
            entities_column=COL_ENTITIES_FOR_REPLACE, instructions=instructions, retry=retry
        )
        == explicit
    )


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("instructions", [None, "Keep {{ braces }} as written."])
def test_the_heading_and_line_parameters_are_the_only_lines_that_change(retry: bool, instructions: str | None) -> None:
    heading, line = "<heading under test>", "<line under test {{ entity.id }}>"
    default = _get_replacement_mapping_prompt(
        entities_column=COL_SLOTS_FOR_REPLACE, instructions=instructions, retry=retry
    ).splitlines()
    given = _get_replacement_mapping_prompt(
        entities_column=COL_SLOTS_FOR_REPLACE,
        instructions=instructions,
        retry=retry,
        entity_heading=heading,
        entity_line=line,
    ).splitlines()

    assert len(default) == len(given)
    assert [(a, b) for a, b in zip(default, given) if a != b] == [(_ENTITY_HEADING, heading), (_ENTITY_LINE, line)]
    loop = given.index(heading)
    assert COL_SLOTS_FOR_REPLACE in given[loop + 1] and given[loop + 2] == line  # the line is the loop's body


def test_todays_callers_build_the_default_prompt(
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
    stub_rewrite_model_selection: RewriteModelSelection,
) -> None:
    """``generate_validated_maps``, ``generate_map_only`` (Rewrite's staged path) and the combined Rewrite graph each
    send the prompt the builder gives with its default heading and line."""

    def default(retry: bool = False) -> str:
        return _get_replacement_mapping_prompt(
            entities_column=COL_ENTITIES_FOR_REPLACE,
            retry=retry,
            entity_heading=_ENTITY_HEADING,
            entity_line=_ENTITY_LINE,
        )

    frame = _records(TWO[0])[0].assign(
        **{
            COL_ENTITIES_BY_VALUE: [
                {"entities_by_value": [{"value": "Alice", "labels": [FN]}, {"value": "Bob", "labels": [FN]}]}
            ]
        }
    )
    for method in ("generate_validated_maps", "generate_map_only"):
        adapter = _Adapter(lambda call, row: {"replacements": []})
        stub = Mock()
        stub.run_workflow.side_effect = adapter
        getattr(LlmReplaceWorkflow(adapter=stub), method)(
            frame, model_configs=stub_model_configs, selected_models=stub_replace_model_selection
        )
        expected = [default(), default(retry=True)] if method == "generate_validated_maps" else [default()]
        assert [column.prompt for column in adapter.columns] == expected, method

    graph = CombinedRewriteWorkflow(adapter=Mock()).build_graph(
        selected_models=stub_rewrite_model_selection,
        replace_model_selection=stub_replace_model_selection,
        privacy_goal=PrivacyGoal(
            protect="Protect direct identifiers from re-identification.",
            preserve="General utility and semantic meaning.",
        ),
        evaluation=EvaluationCriteria(max_repair_iterations=1),
        data_summary=None,
        strict_entity_protection=False,
    )
    prompts = [
        c.prompt
        for c in graph.columns
        if isinstance(c, LLMStructuredColumnConfig) and c.name == COL_REPLACEMENT_MAP_RAW
    ]
    assert prompts == [default()]


def test_the_first_answer_is_the_first_one_match_answers_accepts() -> None:
    """A blank or non-string synthetic is not an answer, so the first answer skips it, as ``match_answers`` does."""
    from anonymizer.engine.replace.llm_replace_workflow import _first_answers

    response = {
        "replacements": [
            {"id": "c1", "synthetic": "  "},
            {"id": "c1", "synthetic": 7},
            {"id": "c1", "synthetic": "Noah"},
            {"id": "c1", "synthetic": "Other"},
            {"id": "c2", "synthetic": "Kim"},
        ]
    }
    assert _first_answers(response, {"c1"}) == {"c1": "Noah"}


@pytest.mark.parametrize("first_answer", [True, False], ids=["first-answer-on", "first-answer-off"])
def test_the_failure_reason_counts_only_unresolved_duplicates(
    first_answer: bool,
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Nothing is answered at first; the retry answers Alice and Bob twice each, differently, and omits Carol. With
    the first answer taken, the record still fails for Carol alone, and the reason counts one missing slot and no
    duplicate; the counter and the log count two slots in one record. With it off, the two duplicates count too."""
    monkeypatch.setattr(llm_replace_workflow, "SURVIVING_DUPLICATE_TAKES_FIRST_ANSWER", first_answer)
    twice = _by_alias(skip=["Carol"], extra=[{"id": "c1", "synthetic": "Other"}, {"id": "c2", "synthetic": "Else"}])
    adapter = _Adapter(_per_call(lambda call, row: {"replacements": []}, twice))
    with caplog.at_level(logging.WARNING, logger="anonymizer"):
        result = _run(
            adapter,
            _records(("r1", "Alice met Bob and Carol.", ["Alice", "Bob", "Carol"])),
            stub_model_configs,
            stub_replace_model_selection,
        )

    assert len(adapter.frames) == 2
    assert [f.record_id for f in result.failed_records] == ["r1"]
    reason = result.failed_records[0].reason
    if first_answer:
        assert "1 requested slot(s) have no answer (missing=1, duplicate=0)" in reason
        assert result.problem_counts == {"missing": 4, "duplicate": 2, "duplicate_first_answer": 2}
        assert "took the first answer for 2 slot(s) in 1 record(s)" in caplog.text
    else:
        assert "3 requested slot(s) have no answer (missing=1, duplicate=2)" in reason
        assert result.problem_counts == {"missing": 4, "duplicate": 2}
        assert "took the first answer" not in caplog.text


def _prompt_chars(adapter: _Adapter, call: int) -> int:
    """The rendered size of call ``call``'s one request row."""
    size = rendered_prompt_chars(adapter.columns[call].prompt, adapter.frames[call].iloc[0].to_dict())
    assert size is not None
    return size


def _run_capped(
    adapter: _Adapter, records: tuple, models: list[ModelConfig], selection: ReplaceModelSelection, cap: int
):
    frame, targets, mentions = records
    stub = Mock()
    stub.run_workflow.side_effect = adapter
    return LlmReplaceWorkflow(adapter=stub, max_prompt_chars=cap).generate_slot_assignments(
        frame, targets=targets, mentions=mentions, model_configs=models, selected_models=selection
    )


def test_a_request_at_the_prompt_limit_is_sent_and_one_character_over_is_a_failed_record(
    stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    single = ("r1", TWO[0][1], ["Alice"])
    measured = _Adapter(_by_alias())
    _run(measured, _records(single), stub_model_configs, stub_replace_model_selection)
    size = _prompt_chars(measured, 0)

    at_limit = _Adapter(_by_alias())
    sent = _run_capped(at_limit, _records(single), stub_model_configs, stub_replace_model_selection, size)
    over = _Adapter(_by_alias())
    refused = _run_capped(over, _records(single), stub_model_configs, stub_replace_model_selection, size - 1)

    assert len(at_limit.frames) == 1 and sent.failed_records == [] and sent.source_positions == (0,)
    assert over.frames == [] and refused.source_positions == () and refused.answered == ()
    assert refused.failed_records == [
        FailedRecord(
            "r1",
            FailureStep.REPLACE_MAP_GENERATION,
            f"Replacement map request too long: the record has 26 characters and its prompt renders to {size:,} "
            f"characters, over the {size - 1:,}-character prompt limit; the record is too long for one map request",
        )
    ]


def test_a_divisible_request_one_character_over_is_sent_as_two_fitting_parts(
    stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    measured = _Adapter(_by_alias())
    whole = _run(measured, _records(TWO[0]), stub_model_configs, stub_replace_model_selection)
    limit = _prompt_chars(measured, 0) - 1
    adapter = _Adapter(_by_alias())
    split = _run_capped(adapter, _records(TWO[0]), stub_model_configs, stub_replace_model_selection, limit)
    assert len(adapter.frames) == 1 and len(adapter.frames[0]) == 2
    assert _answers(split) == _answers(whole)
    assert split.failed_records == [] and split.source_positions == (0,)
    for _, row in adapter.frames[0].iterrows():
        size = rendered_prompt_chars(adapter.columns[0].prompt, row.to_dict())
        assert size is not None and size <= limit


def test_a_retry_request_over_the_prompt_limit_fails_its_record_with_the_retry_reason(
    stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    # A long accepted answer makes the retry's context, and so its prompt, longer than the first request's.
    names = {**NAMES, "Alice": "M" * 400}
    measured = _Adapter(_per_call(_by_alias(names, skip=["Bob"]), _by_alias(names)))
    _run(measured, _records(TWO[0]), stub_model_configs, stub_replace_model_selection)
    first, retry = _prompt_chars(measured, 0), _prompt_chars(measured, 1)
    assert retry > first

    adapter = _Adapter(_per_call(_by_alias(names, skip=["Bob"]), _by_alias(names)))
    result = _run_capped(adapter, _records(TWO[0]), stub_model_configs, stub_replace_model_selection, retry - 1)

    assert len(adapter.frames) == 1
    assert result.source_positions == ()
    assert result.failed_records == [
        FailedRecord(
            "r1",
            FailureStep.REPLACE_MAP_GENERATION,
            f"Replacement map retry request too long: the record has 26 characters and its prompt renders to "
            f"{retry:,} characters, over the {retry - 1:,}-character prompt limit; the record is too long for one "
            "map request",
        )
    ]


def test_preselected_entries_do_not_rebuild_covered_aliases(
    stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    adapter = _Adapter(_by_alias(skip=["Carol"]))
    records = _records(("r1", "Alice Bob Carol", ["Alice", "Bob", "Carol"]))
    _, targets, mentions = records
    request = build_request(
        "scope",
        0,
        targets[0],
        mentions,
        bind(mentions, (), "session"),
        include={(BY_VALUE, "", "bob"), (BY_VALUE, "", "carol")},
    )
    result = _run(adapter, records, stub_model_configs, stub_replace_model_selection, requests=[request])
    assert [[item["value"] for item in frame[COL_SLOTS_FOR_REPLACE].iloc[0]] for frame in adapter.frames] == [
        ["Bob", "Carol"],
        ["Carol"],
    ]
    assert result.source_positions == ()
    assert len(result.failed_records) == 1
    assert result.partial == ((request, {"c2": "Noah"}),)
    assert "Alice" not in adapter.frames[1][COL_REPLACEMENT_RETRY_CONTEXT].iloc[0]
