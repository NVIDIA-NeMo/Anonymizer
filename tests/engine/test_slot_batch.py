# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded Substitute requests through the stock planner and a reordering, budget-aware local adapter."""

from __future__ import annotations

import json
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import replace
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest

from anonymizer.engine.constants import (
    COL_REPLACED_TEXT,
    COL_REPLACEMENT_MAP,
    COL_REPLACEMENT_RETRY_CONTEXT,
    COL_SLOT_REDRAW_FORBIDDEN,
    COL_SLOT_REQUEST_ATTEMPT,
    COL_SLOT_REQUEST_ID,
    COL_SLOTS_FOR_REPLACE,
    COL_TAGGED_TEXT,
    COL_TEXT,
)
from anonymizer.engine.graph_core.authoring import GraphScope, Identity, ProtectionGraph
from anonymizer.engine.graph_core.session import Session, SessionSnapshot, SubjectKey
from anonymizer.engine.graph_core.span import Span
from anonymizer.engine.ndd.adapter import WorkflowRunResult
from anonymizer.engine.ndd.backend import BackendRun
from anonymizer.engine.replace import slot_batch
from anonymizer.engine.replace.llm_replace_workflow import LlmReplaceWorkflow
from anonymizer.engine.replace.replace_runner import ReplacementResult
from tests.engine.test_substitute_record_route import FN, _bound_run, _BoundModel, _frame

NAMES = {"Alice": "Maya", "Bob": "Omar", "Carol": "Erin", "Dan": "Jack"}


class _Budget(_BoundModel):
    def __init__(self, limit: int, *, omit: tuple[str, ...] = (), refuse: tuple[str, ...] = ()) -> None:
        super().__init__({})
        self.limit = limit
        self.omit = omit
        self.refuse = refuse
        self.sized: dict[str, dict[str, object]] = {}
        self.sent: list[dict[str, Any]] = []
        self.reject: set[str] = set()
        self.drop: set[str] = set()
        self.stale = False

    @contextmanager
    def slot_budget(self, column: object, *_: object) -> Generator[Callable[[dict[str, Any]], bool]]:
        self.measured_column = column

        def fits(row: dict[str, Any]) -> bool:
            lines = row[COL_SLOTS_FOR_REPLACE]
            if len(lines) > self.limit or any(line["value"] in self.reject for line in lines):
                return False
            self.sized[row[COL_SLOT_REQUEST_ID]] = dict(row)
            return True

        yield fits

    def run_workflow(self, frame: pd.DataFrame, **kwargs: Any) -> WorkflowRunResult:
        assert kwargs["columns"][0] is self.measured_column
        out = frame.copy()
        payloads = []
        keep = []
        for index, row in enumerate(out.to_dict("records")):
            self.sent.append(row)
            sized = self.sized[row[COL_SLOT_REQUEST_ID]]
            for column in kwargs["columns"][0].required_columns:
                assert row[column] == sized[column]
            attempt = row[COL_SLOT_REQUEST_ATTEMPT]
            lines = row[COL_SLOTS_FOR_REPLACE]
            if not any(line["value"] in self.drop for line in lines):
                keep.append(index)
            payloads.append(
                {
                    "replacements": [
                        {
                            "id": line["id"],
                            "synthetic": value if attempt == 0 and value in self.refuse else NAMES[value],
                        }
                        for line in reversed(lines)
                        if (value := line["value"]) not in self.omit or attempt
                    ]
                }
            )
        out[COL_REPLACEMENT_MAP] = payloads
        if self.stale:
            out[COL_SLOT_REQUEST_ID] = out[COL_SLOT_REQUEST_ID].iloc[::-1].tolist()
        return WorkflowRunResult(dataframe=out.iloc[keep[::-1]].reset_index(drop=True), failed_records=[])


def _run(model: _Budget, text: str, session: Session | None = None) -> ReplacementResult:
    marks = [(name, FN) for name in text.split() if name in NAMES]
    frame = _frame((text, marks))
    scope = GraphScope()
    return _bound_run(frame, ProtectionGraph(scope, (scope.datum(text),)), model, session)


@pytest.mark.parametrize("stable", [False, True])
def test_source_order_guard_and_release_match_whole_request_across_partitions(stable: bool) -> None:
    text = "Alice Bob Carol Dan Alice"
    outputs = []
    for limit in (10, 2, 1):
        session = Session(stable_replacements=True) if stable else None
        model = _Budget(limit, refuse=("Alice", "Carol"))
        result = _run(model, text, session)
        assert not result.failed_records
        assert all(o.protected for o in result.outcomes or ())
        outputs.append(
            (result.dataframe[COL_REPLACED_TEXT].tolist(), session.snapshot().to_bytes() if session else None)
        )
        sent = model.sent
        assert [row[COL_SLOT_REQUEST_ATTEMPT] for row in sent] == [0] * ((4 + limit - 1) // limit) + (
            [] if stable else [2] * ((2 + limit - 1) // limit)
        )
        for row in sent:
            if row[COL_SLOT_REQUEST_ATTEMPT] == 2:
                assert row[COL_SLOT_REDRAW_FORBIDDEN] == [line["value"] for line in row[COL_SLOTS_FOR_REPLACE]]
        if session:
            restored = Session.restore(SessionSnapshot.from_bytes(session.snapshot().to_bytes()))
            with patch.object(slot_batch, "pack", side_effect=AssertionError):
                assert _run(model, text, restored).dataframe[COL_REPLACED_TEXT].tolist() == outputs[-1][0]
    assert outputs[0] == outputs[1] == outputs[2]


def test_retry_and_accepted_context_remain_local_to_the_first_physical_read() -> None:
    model = _Budget(2, omit=("Bob", "Dan"))
    result = _run(model, "Alice Bob Carol Dan")
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Maya Omar Erin Jack"]
    assert [r[COL_SLOT_REQUEST_ATTEMPT] for r in model.sent] == [0, 0, 1, 1]
    for row, alias, accepted in zip(model.sent[2:], ["c2", "c4"], ["Alice", "Carol"], strict=True):
        assert [line["id"] for line in row[COL_SLOTS_FOR_REPLACE]] == [alias]
        context = json.loads(row[COL_REPLACEMENT_RETRY_CONTEXT])
        assert [answer["original"] for answer in context["replacements"]] == [accepted]


@pytest.mark.parametrize("length", [22_031, 43_000, 126_000, 545_032])
def test_long_text_uses_only_occupied_views_and_preserves_whole_fit(length: int) -> None:
    text = "Alice " + "x" * (length - 16) + " Bob Alice"
    model = _Budget(8)
    result = _run(model, text)
    assert len(text) == length
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [text.replace("Alice", "Maya").replace("Bob", "Omar")]
    assert [line["value"] for row in model.sent for line in row[COL_SLOTS_FOR_REPLACE]] == ["Alice", "Bob"]
    if length == 22_031:
        assert len(model.sent) == 1 and model.sent[0][COL_TEXT] == text
    else:
        assert len(model.sent) == 2
        for row in model.sent:
            assert len(row[COL_TEXT]) <= 12_000
            assert row[COL_TEXT] in text
            assert "<first_name>" in row[COL_TAGGED_TEXT]


@pytest.mark.parametrize("failure", ["drop", "reject"])
def test_failed_part_withholds_its_target_and_preserves_independent_sibling(failure: str) -> None:
    model = _Budget(1)
    getattr(model, failure).add("Bob")
    frame = _frame(("Alice Bob Carol", [("Alice", FN), ("Bob", FN), ("Carol", FN)]), ("Alice", [("Alice", FN)]))
    scope = GraphScope()
    targets = tuple(scope.datum(t) for t in frame[COL_TEXT])
    graph = ProtectionGraph(
        scope, targets, identities=tuple(Identity(d, Span(0, 5), SubjectKey("same")) for d in targets)
    )
    result = _bound_run(frame, graph, model)
    assert [f.record_id for f in result.failed_records] == ["r0"]
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Maya"]
    if failure == "reject":
        assert "over_limit" in result.failed_records[0].reason
        assert all(r[COL_SLOTS_FOR_REPLACE][0]["value"] != "Bob" for r in model.sent)


def test_all_oversized_and_stale_parts_never_publish() -> None:
    for stale in [False, True]:
        model = _Budget(1 if stale else 0)
        model.stale = stale
        session = Session(stable_replacements=True)
        before = session.snapshot().to_bytes()
        result = _run(model, "Alice Bob", session)
        assert [f.record_id for f in result.failed_records] == ["r0"]
        assert session.snapshot().to_bytes() == before
        assert len(model.sent) == (4 if stale else 0)


def test_a_malformed_second_redraw_envelope_invalidates_the_first_reply() -> None:
    model = _Budget(1, refuse=("Alice",))
    send = LlmReplaceWorkflow._run_slot_generation

    def duplicate(workflow: LlmReplaceWorkflow, frame: pd.DataFrame, **kwargs: Any) -> BackendRun:
        result = send(workflow, frame, **kwargs)
        if kwargs.get("redraw"):
            bad = result.dataframe.copy()
            bad[COL_REPLACEMENT_MAP] = None
            return replace(result, dataframe=pd.concat([result.dataframe, bad]), source_positions=(0, 0))
        return result

    with patch.object(LlmReplaceWorkflow, "_run_slot_generation", duplicate):
        result = _run(model, "Alice Bob")
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["[SUBSTITUTE_FIRST_NAME_1] Omar"]


_DENSE = "Alice Bob " + "x " * 6500 + "Carol " + "x " * 6500 + "Dan"


def test_full_occupied_coverage_prefers_a_known_fit_and_keeps_physical_retry_context() -> None:
    model = _Budget(8, omit=("Bob",), refuse=("Alice", "Carol", "Dan"))
    result = _run(model, _DENSE)
    assert not result.failed_records
    initial, retry, redraw = model.sent
    assert [r[COL_SLOT_REQUEST_ATTEMPT] for r in model.sent] == [0, 1, 2]
    assert initial[COL_TEXT] == redraw[COL_TEXT] == _DENSE
    # One retry owner no longer needs the full text. It may still see accepted answers from its own prompt.
    assert len(retry[COL_TEXT]) <= 12_000
    assert [row["original"] for row in json.loads(retry[COL_REPLACEMENT_RETRY_CONTEXT])["replacements"]] == [
        "Alice",
        "Carol",
        "Dan",
    ]
    assert redraw[COL_SLOT_REDRAW_FORBIDDEN] == ["Alice", "Carol", "Dan"]


def test_a_later_fit_cannot_expand_a_split_request_on_retry_or_redraw() -> None:
    class Adapter(_Budget):
        def run_workflow(self, frame: pd.DataFrame, **kwargs: Any) -> WorkflowRunResult:
            self.limit = 8
            return super().run_workflow(frame, **kwargs)

    model = Adapter(2, omit=("Bob",), refuse=("Alice", "Carol", "Dan"))
    result = _run(model, _DENSE)
    assert not result.failed_records
    assert [r[COL_SLOT_REQUEST_ATTEMPT] for r in model.sent] == [0, 0, 0, 1, 2, 2, 2]
    assert all(len(row[COL_TEXT]) <= 12_000 for row in model.sent)
    first, middle, last, retry, *redraws = model.sent
    assert [row[COL_TEXT] for row in redraws] == [row[COL_TEXT] for row in (first, middle, last)]
    assert retry[COL_TEXT] == first[COL_TEXT]
    assert [r["original"] for r in json.loads(retry[COL_REPLACEMENT_RETRY_CONTEXT])["replacements"]] == ["Alice"]


def test_unknown_required_singleton_may_be_wider_than_the_estimate() -> None:
    from anonymizer.engine.replace.occurrence_plan import bind, build_request
    from tests.engine import test_occurrence_plan as cases

    text = "A" + "\u0301" * 25_000
    graph = cases.build((text, [(text, FN)], []))
    request = build_request("q", 0, graph.targets[0], graph.mentions, bind(graph.mentions, (), "record"))
    batch = slot_batch.prepare_batch(
        _frame((text, [(text, FN)])), [slot_batch.SlotInput(0, request)], lambda *_: {}, lambda _: None
    )
    assert batch.frame[COL_TEXT].tolist() == [text]
    assert batch.packed.parts[0].unknown_budget


def test_accepting_custom_budget_still_observes_the_final_renderer_limit() -> None:
    from typing import cast

    from anonymizer.engine.ndd.adapter import NddAdapter
    from anonymizer.engine.replace.replace_runner import ReplacementWorkflow

    class Adapter(_Budget):
        def runner(self) -> ReplacementWorkflow:
            # The source fits this cap. The complete rendered prompt with alias lines does not.
            llm = LlmReplaceWorkflow(cast(NddAdapter, self), max_prompt_chars=len(_DENSE) + 10)
            return ReplacementWorkflow(llm_workflow=llm)

    model = Adapter(8)
    result = _run(model, _DENSE)
    assert not result.failed_records
    assert len(model.sent) == len(model.sized) == 3
    assert all(len(row[COL_TEXT]) <= 12_000 for row in model.sent)


def _overlap(*, reverse: bool = False, repeat: bool = False) -> str:
    # Two adjacent owners share the alias next to their 10,800-character cut.
    near = ("x " * 5_240 + "Alice " + "x " * 1_000 + "Bob ") if reverse else ("Alice " + "x " * 5_500 + "Bob ")
    return near + "x " * 9_000 + ("Alice" if repeat else "end")


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("stable", [False, True])
def test_one_complete_overlap_serves_both_owners_and_pins_retry(reverse: bool, stable: bool) -> None:
    text = _overlap(reverse=reverse)
    missing = "Alice" if reverse else "Bob"
    accepted = "Bob" if reverse else "Alice"
    model = _Budget(2, omit=(missing,))
    result = _run(model, text, Session(stable_replacements=True) if stable else None)

    assert not result.failed_records
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [text.replace("Alice", "Maya").replace("Bob", "Omar")]
    initial, retry = model.sent
    assert initial[COL_TEXT] == retry[COL_TEXT]
    assert len(initial[COL_TEXT]) <= 12_000
    assert [line["value"] for line in initial[COL_SLOTS_FOR_REPLACE]] == ["Alice", "Bob"]
    assert [line["value"] for line in retry[COL_SLOTS_FOR_REPLACE]] == [missing]
    assert [r["original"] for r in json.loads(retry[COL_REPLACEMENT_RETRY_CONTEXT])["replacements"]] == [accepted]


def test_only_a_known_fit_can_move_an_alias_and_redraw_keeps_the_read() -> None:
    text = _overlap()
    model = _Budget(2, refuse=("Bob",))
    assert not _run(model, text).failed_records
    first, redraw = model.sent
    assert redraw[COL_SLOT_REQUEST_ATTEMPT] == 2
    assert first[COL_TEXT] == redraw[COL_TEXT]
    assert redraw[COL_SLOT_REDRAW_FORBIDDEN] == ["Bob"]
    for bounded, source in [(_Budget(1), text), (_Budget(2), _overlap(repeat=True))]:
        assert not _run(bounded, source).failed_records
        left, right = bounded.sent
        assert left[COL_TEXT] != right[COL_TEXT]
        assert [line["value"] for row in bounded.sent for line in row[COL_SLOTS_FOR_REPLACE]] == ["Alice", "Bob"]


def test_incomplete_overlap_can_split_its_retry_without_switching_reads() -> None:
    class ShrinkOnRetry(_Budget):
        def run_workflow(self, frame: pd.DataFrame, **kwargs: Any) -> WorkflowRunResult:
            self.limit = 1
            return super().run_workflow(frame, **kwargs)

    text = _overlap().replace("Bob ", "Bob Carol ")
    model = ShrinkOnRetry(3, omit=("Bob", "Carol"))
    result = _run(model, text)
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [
        text.replace("Alice", "Maya").replace("Bob Carol", "Omar Erin")
    ]
    initial, *retries = model.sent
    assert [r[COL_SLOT_REQUEST_ATTEMPT] for r in retries] == [1, 1]
    assert all(r[COL_TEXT] == initial[COL_TEXT] for r in retries)
    assert [line["value"] for r in retries for line in r[COL_SLOTS_FOR_REPLACE]] == ["Bob", "Carol"]
    for row in retries:
        context = json.loads(row[COL_REPLACEMENT_RETRY_CONTEXT])
        assert [answer["original"] for answer in context["replacements"]] == ["Alice"]


def test_overlap_never_drops_accepted_context_to_make_a_retry_fit() -> None:
    class TightRetry(_Budget):
        @contextmanager
        def slot_budget(self, column: object, *_: object) -> Generator[Callable[[dict[str, Any]], bool]]:
            with super().slot_budget(column) as measure:

                def fits(row: dict[str, Any]) -> bool:
                    if row[COL_SLOT_REQUEST_ATTEMPT] == 1:
                        context = json.loads(row[COL_REPLACEMENT_RETRY_CONTEXT])
                        assert [r["original"] for r in context["replacements"]] == ["Alice"]
                        return False
                    return measure(row)

                yield fits

    model = TightRetry(2, omit=("Bob",))
    session = Session(stable_replacements=True)
    before = session.snapshot().to_bytes()
    result = _run(model, _overlap(), session)
    assert len(model.sent) == 1
    assert len(result.failed_records) == 1 and "over_limit" in result.failed_records[0].reason
    assert session.snapshot().to_bytes() == before
