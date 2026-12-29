# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record mode asks once more for every slot whose answer was refused (the redraw), then gives a slot still refused
a placeholder. The redraw is one request per Record, listing only its refused slots and naming only its refused
candidates as forbidden; it passes the prompt size guard, and a redraw that is skipped or fails leaves placeholders,
never a failed Record. A stable Session's pair path keeps its fold fallback and gets no redraw.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

import pandas as pd
import pytest

from anonymizer.config.replace_strategies import Substitute
from anonymizer.engine.constants import (
    COL_ENTITIES_FOR_REPLACE,
    COL_REPLACED_TEXT,
    COL_REPLACEMENT_MAP,
    COL_SLOT_REDRAW_FORBIDDEN,
    COL_SLOT_REQUEST_ATTEMPT,
    COL_SLOTS_FOR_REPLACE,
    COL_TAGGED_TEXT,
)
from anonymizer.engine.detection.result import DetectionFrame
from anonymizer.engine.errors import AnonymizerWorkflowError
from anonymizer.engine.graph_core.session import Session
from anonymizer.engine.ndd.adapter import FailedRecord, NddAdapter, WorkflowRunResult
from anonymizer.engine.ndd.model_loader import load_default_model_selection
from anonymizer.engine.ndd.prompt_size import rendered_prompt_chars
from anonymizer.engine.replace.llm_replace_workflow import LlmReplaceWorkflow
from anonymizer.engine.replace.replace_runner import ReplacementResult, ReplacementWorkflow
from anonymizer.measurement import MeasurementCollector, measurement_session
from tests.engine.test_substitute_record_route import CONFIGS, FN, _frame

FIELDS = (
    "substitute_refusals_claims",
    "substitute_refusals_own_text",
    "substitute_refusals_missing_row",
    "substitute_refusals_other",
    "substitute_refusals_overlap",
    "substitute_redraw_requests",
    "substitute_redraw_recovered",
    "substitute_placeholders_after_redraw",
    "substitute_redraw_skipped_over_limit",
    "substitute_redraw_failed",
)
DROP = object()


class _Model:
    """Answers each request line with ``first[value]`` on the first and retry attempts, and ``redraw[value]`` on the
    redraw (attempt 2); a value missing from ``redraw`` is left unanswered there. ``redraw_cell=DROP`` drops every
    redraw row; a callable replaces each redraw cell. Every request row is kept."""

    def __init__(self, first: Mapping[str, str], redraw: Mapping[str, str] | None = None, redraw_cell: Any = None):
        self.first, self.redraw, self.redraw_cell = first, redraw or {}, redraw_cell
        self.rows: list[dict[str, Any]] = []
        self.prompts: list[str] = []
        self.previews: list[tuple[int, int | None]] = []  # (attempt, preview_num_records) per call
        self.raise_on_redraw = False

    def run_workflow(
        self, frame: pd.DataFrame, *, columns: list[Any], preview_num_records: int | None = None, **_: Any
    ) -> WorkflowRunResult:
        out = frame.copy().reset_index(drop=True)
        if COL_SLOT_REQUEST_ATTEMPT in out.columns and len(out):
            attempt = int(out[COL_SLOT_REQUEST_ATTEMPT].iloc[0])
            self.previews.append((attempt, preview_num_records))
            if attempt == 2 and self.raise_on_redraw:
                raise AnonymizerWorkflowError("scripted redraw failure")
        cells, keep, failed = [], [], []
        for position, row in out.iterrows():
            self.rows.append(row.to_dict())
            self.prompts.append(columns[0].prompt)
            if COL_SLOTS_FOR_REPLACE in out.columns:
                redraw = int(row[COL_SLOT_REQUEST_ATTEMPT]) == 2
                if redraw and self.redraw_cell is DROP:
                    failed.append(FailedRecord(str(row["_anonymizer_record_id"]), "replace-map-generation", "x"))
                    continue
                names = self.redraw if redraw else self.first
                items = [
                    {"id": line["id"], "synthetic": names[line["value"]]}
                    for line in row[COL_SLOTS_FOR_REPLACE]
                    if line["value"] in names
                ]
                cell: Any = {"replacements": items}
                if redraw and callable(self.redraw_cell):
                    cell = self.redraw_cell(cell)
            else:
                cell = {
                    "replacements": [
                        {"original": e["value"], "label": label, "synthetic": self.first[e["value"]]}
                        for e in row[COL_ENTITIES_FOR_REPLACE]
                        for label in e["labels"]
                    ]
                }
            keep.append(position)
            cells.append(cell)
        result = out.iloc[keep].reset_index(drop=True)
        result[COL_REPLACEMENT_MAP] = pd.Series(cells, dtype=object)
        return WorkflowRunResult(dataframe=result, failed_records=failed)

    def redraws(self) -> list[dict[str, Any]]:
        return [r for r in self.rows if COL_SLOT_REQUEST_ATTEMPT in r and int(r[COL_SLOT_REQUEST_ATTEMPT]) == 2]


def _run(
    frame: pd.DataFrame,
    model: _Model,
    *,
    missing: Sequence[int] = (),
    method: Substitute | None = None,
    max_prompt_chars: int | None = None,
    preview_num_records: int | None = None,
) -> tuple[ReplacementResult, dict[str, Any]]:
    extra = {} if max_prompt_chars is None else {"max_prompt_chars": max_prompt_chars}
    runner = ReplacementWorkflow(llm_workflow=LlmReplaceWorkflow(adapter=cast(NddAdapter, model), **extra))
    kept = [i for i in range(len(frame)) if i not in missing]
    failed = [FailedRecord(f"r{i}", "entity-detection", "other") for i in missing]
    detected = DetectionFrame(frame.iloc[kept].reset_index(drop=True), failed, tuple(kept))
    kwargs: dict[str, Any] = {
        "replace_method": method or Substitute(),
        "model_configs": CONFIGS,
        "selected_models": load_default_model_selection().replace,
    }
    if method is not None and method.consistency == "session":
        kwargs["session"] = Session(stable_replacements=True)
    if preview_num_records is not None:
        kwargs["preview_num_records"] = preview_num_records
    collector = MeasurementCollector()
    with measurement_session(collector):
        result = runner.run_with_detection(frame, detect=lambda _: detected, **kwargs)
    folds = [r for r in collector.records if r.get("stage") == "LlmReplaceWorkflow.fold"]
    assert len(folds) == 1
    return result, {f: folds[0].get(f) for f in FIELDS}


def _counts(**nonzero: int) -> dict[str, int]:
    return {f: nonzero.get(f.removeprefix("substitute_"), 0) for f in FIELDS}


def _met(result: ReplacementResult) -> None:
    """No Record fails after detection; the Records the test drops at detection stay failed there."""
    assert [f for f in result.failed_records if f.step != "entity-detection"] == []
    assert all(o.qualification == "met" for o in result.outcomes or ())


OWN = ("Alice met Bob near Carol's house.", [("Alice", FN), ("Bob", FN)])
TOKEN = "[SUBSTITUTE_FIRST_NAME_1]"


def test_a_refused_slot_is_asked_once_more_and_the_new_answer_is_used() -> None:
    model = _Model({"Alice": "Carol", "Bob": "Dan"}, {"Alice": "Erin"})
    result, counts = _run(_frame(OWN), model)
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Erin met Dan near Carol's house."]
    redraws = model.redraws()
    assert len(redraws) == 1
    assert [line["value"] for line in redraws[0][COL_SLOTS_FOR_REPLACE]] == ["Alice"]
    assert list(redraws[0][COL_SLOT_REDRAW_FORBIDDEN]) == ["Carol"]
    assert result.placeholder_counts == {}
    assert counts == _counts(refusals_own_text=1, redraw_requests=1, redraw_recovered=1)
    _met(result)


def test_the_redraw_prompt_names_the_forbidden_values_and_no_reason() -> None:
    model = _Model({"Alice": "Carol", "Bob": "Dan"}, {"Alice": "Erin"})
    _run(_frame(OWN), model)
    prompt = model.prompts[-1]
    row = model.redraws()[0]
    rendered = rendered_prompt_chars(prompt, row)
    assert rendered is not None
    assert COL_SLOT_REDRAW_FORBIDDEN in prompt
    for word in ("own_text", "missing", "detect", "refus"):
        assert word not in prompt


def test_a_redraw_answer_refused_again_gets_a_placeholder_and_no_further_request() -> None:
    model = _Model({"Alice": "Carol", "Bob": "Dan"}, {"Alice": "carol"})
    result, counts = _run(_frame(OWN), model)
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [f"{TOKEN} met Dan near Carol's house."]
    assert len(model.redraws()) == 1
    assert counts == _counts(refusals_own_text=1, redraw_requests=1, placeholders_after_redraw=1)
    _met(result)


def test_a_slot_unanswered_in_the_redraw_gets_a_placeholder() -> None:
    model = _Model({"Alice": "Carol", "Bob": "Dan"}, {})
    result, counts = _run(_frame(OWN), model)
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [f"{TOKEN} met Dan near Carol's house."]
    assert counts == _counts(refusals_own_text=1, redraw_requests=1, placeholders_after_redraw=1)
    _met(result)


def test_a_failed_redraw_gives_placeholders_and_never_fails_the_record() -> None:
    model = _Model({"Alice": "Carol", "Bob": "Dan"}, redraw_cell=DROP)
    result, counts = _run(_frame(OWN), model)
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [f"{TOKEN} met Dan near Carol's house."]
    assert counts == _counts(refusals_own_text=1, redraw_requests=1, redraw_failed=1, placeholders_after_redraw=1)
    _met(result)


def test_an_unreadable_redraw_reply_gives_placeholders() -> None:
    model = _Model({"Alice": "Carol", "Bob": "Dan"}, redraw_cell=lambda _: "not a map")
    result, counts = _run(_frame(OWN), model)
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [f"{TOKEN} met Dan near Carol's house."]
    assert counts["substitute_placeholders_after_redraw"] == 1
    _met(result)


def test_a_redraw_over_the_prompt_limit_is_not_sent() -> None:
    """A long refused candidate makes the redraw prompt larger than the first request; with the cap at the first
    request's size the redraw is skipped, and the slot takes a placeholder."""
    phrase = "the old harbour master of the northern quay " * 8
    text = f"Alice met Bob. {phrase.strip()}."
    frame = _frame((text, [("Alice", FN), ("Bob", FN)]))
    measured = _Model({"Alice": phrase.strip(), "Bob": "Dan"}, {"Alice": "Erin"})
    _run(frame, measured)
    first, redraw = (rendered_prompt_chars(p, r) for p, r in zip(measured.prompts, measured.rows))
    assert first is not None and redraw is not None and redraw > first
    model = _Model({"Alice": phrase.strip(), "Bob": "Dan"}, {"Alice": "Erin"})
    result, counts = _run(frame, model, max_prompt_chars=first)
    assert model.redraws() == []
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [f"{TOKEN} met Dan. {phrase.strip()}."]
    assert counts == _counts(refusals_own_text=1, redraw_skipped_over_limit=1, placeholders_after_redraw=1)
    _met(result)


def test_every_record_mode_refusal_of_the_value_is_redrawn_and_counted_by_first_cause() -> None:
    """original_value (Bob's answer is Alice), the claims rule (another Record's full name), own_text and missing_row
    each send the slot to the redraw, once per Record."""
    frame = _frame(
        ("Alice met Bob near Carol's house.", [("Alice", FN), ("Bob", FN)]),
        ("Jane Roe wrote.", [("Jane Roe", "full_name")]),
        ("Vexmarkle Quill paid the rent.", []),
        ("Dora met Eve.", [("Dora", FN), ("Eve", FN)]),
    )
    first = {"Alice": "Carol", "Bob": "Alice", "Jane Roe": "Mia Fox", "Dora": "Jane Roe", "Eve": "Quill"}
    redraw = {"Alice": "Erin", "Bob": "Finn", "Dora": "Gail", "Eve": "Hope"}
    model = _Model(first, redraw)
    result, counts = _run(frame, model, missing=[2])
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [
        "Erin met Finn near Carol's house.",
        "Mia Fox wrote.",
        "Gail met Hope.",
    ]
    assert len(model.redraws()) == 2
    assert [sorted(r[COL_SLOT_REDRAW_FORBIDDEN]) for r in model.redraws()] == [
        ["Alice", "Carol"],
        ["Jane Roe", "Quill"],
    ]
    assert counts == _counts(
        refusals_claims=1,
        refusals_own_text=1,
        refusals_missing_row=1,
        refusals_other=1,
        redraw_requests=2,
        redraw_recovered=4,
    )
    _met(result)


def test_the_redraw_sends_no_missing_record_text_as_context_but_forbids_the_refused_answer() -> None:
    """The redraw's context is the Record's own tagged text, never the missing Record's; its forbidden list holds the
    model's refused answer, here equal to a word of the missing Record's text."""
    frame = _frame(("Account ZQ48213 is late.", []), ("File it under QR3344.", [("QR3344", "account_number")]))
    model = _Model({"QR3344": "ZQ48213"}, {"QR3344": "LM5521"})
    result, counts = _run(frame, model, missing=[0])
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["File it under LM5521."]
    redraw = model.redraws()[0]
    assert list(redraw[COL_SLOT_REDRAW_FORBIDDEN]) == ["ZQ48213"]
    assert "Account" not in str(redraw[COL_TAGGED_TEXT])
    assert counts == _counts(refusals_missing_row=1, redraw_requests=1, redraw_recovered=1)


def test_overlapping_causes_count_once_by_first_cause_and_once_as_overlap() -> None:
    """Carol is in the Record undetected and in a missing Record's text: own_text first, and one overlap."""
    frame = _frame(("Carol lives here.", []), ("Alice met Bob near Carol's house.", [("Alice", FN), ("Bob", FN)]))
    model = _Model({"Alice": "Carol", "Bob": "Dan"}, {"Alice": "Erin"})
    _, counts = _run(frame, model, missing=[0])
    assert counts == _counts(refusals_own_text=1, refusals_overlap=1, redraw_requests=1, redraw_recovered=1)


def test_no_refusal_sends_no_redraw_and_counts_zero() -> None:
    model = _Model({"Alice": "Erin", "Bob": "Dan"})
    result, counts = _run(_frame(OWN), model)
    assert model.redraws() == []
    assert counts == _counts()
    _met(result)


@pytest.mark.parametrize("missing", [(), (0,)])
def test_a_stable_session_counts_refusals_and_sends_no_redraw(missing: tuple[int, ...]) -> None:
    rows = [("Carol lives here.", []), OWN]
    model = _Model({"Alice": "Carol", "Bob": "Dan"}, {"Alice": "Erin"})
    result, counts = _run(_frame(*rows), model, missing=missing, method=Substitute(consistency="session"))
    assert model.redraws() == []
    assert result.dataframe[COL_REPLACED_TEXT].tolist()[-1] == f"{TOKEN} met Dan near Carol's house."
    overlap = 1 if missing else 0
    assert counts == _counts(refusals_own_text=1, refusals_overlap=overlap, placeholders_after_redraw=1)


@pytest.mark.parametrize("label", ["refusal", "redraw", "substitute"])
@pytest.mark.parametrize("consistency", ["record", "session"])
def test_a_label_named_like_a_count_key_is_counted_as_a_label(label: str, consistency: str) -> None:
    """The fold's tally keys (label, step) never mix with its count keys, whatever a label is called."""
    model = _Model({"Alice": "Carol"}, {"Alice": "carol"})
    method = Substitute(consistency=cast(Any, consistency))
    result, counts = _run(_frame(("Alice met Carol.", [("Alice", label)])), model, method=method)
    token = f"[SUBSTITUTE_{label.upper()}_1]"
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [f"{token} met Carol."]
    assert counts["substitute_refusals_own_text"] == 1
    assert counts["substitute_placeholders_after_redraw"] == 1


def test_the_redraw_runs_in_preview_mode_in_a_preview() -> None:
    """A preview's redraw is a preview request too, as its first request and retry are."""
    model = _Model({"Alice": "Carol", "Bob": "Dan"}, {"Alice": "Erin"})
    result, _ = _run(_frame(OWN, ("Zed met Ann.", [("Zed", FN)])), model, preview_num_records=1)
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Erin met Dan near Carol's house."]
    assert [attempt for attempt, _ in model.previews] == [0, 2]
    assert all(preview is not None for _, preview in model.previews)


def test_a_redraw_that_raises_gives_placeholders_and_fails_no_record() -> None:
    model = _Model({"Alice": "Carol", "Bob": "Dan"}, {"Alice": "Erin"})
    model.raise_on_redraw = True
    result, counts = _run(_frame(OWN), model)
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [f"{TOKEN} met Dan near Carol's house."]
    assert counts == _counts(refusals_own_text=1, redraw_requests=1, redraw_failed=1, placeholders_after_redraw=1)
    _met(result)


def test_a_raising_redraw_counts_the_rows_the_size_guard_held_back_as_skipped() -> None:
    """Record 0's redraw is over the cap and is never sent; record 1's is sent and the request raises. Record 0 is
    skipped_over_limit, record 1 a sent request that failed."""
    phrase = "the old harbour master of the northern quay " * 8
    long_text = f"Alice met Bob. {phrase.strip()}."
    rows = ((long_text, [("Alice", FN), ("Bob", FN)]), ("Zed met Ann near Kim's house.", [("Zed", FN), ("Ann", FN)]))
    first = {"Alice": phrase.strip(), "Bob": "Dan", "Zed": "Kim", "Ann": "Lou"}
    measured = _Model(first, {"Alice": "Erin", "Zed": "Ida"})
    _run(_frame(*rows), measured)
    sizes = [rendered_prompt_chars(p, r) for p, r in zip(measured.prompts, measured.rows)]
    assert all(size is not None for size in sizes)
    first_long, first_short, redraw_long, redraw_short = cast(list[int], sizes)
    assert redraw_long > first_long >= max(first_short, redraw_short)
    model = _Model(first, {"Alice": "Erin", "Zed": "Ida"})
    model.raise_on_redraw = True
    result, counts = _run(_frame(*rows), model, max_prompt_chars=first_long)
    assert counts == _counts(
        refusals_own_text=2,
        redraw_requests=1,
        redraw_skipped_over_limit=1,
        redraw_failed=1,
        placeholders_after_redraw=2,
    )
    _met(result)


@pytest.mark.parametrize("consistency", ["record", "session"])
def test_both_modes_count_a_slot_once_across_labels(consistency: str) -> None:
    frame = _frame(("Jordan met Jordan near Carol's house.", [("Jordan", FN), ("Jordan", "country")]))
    model = _Model({"Jordan": "Carol"}, {"Jordan": "carol"})
    _, counts = _run(frame, model, method=Substitute(consistency=cast(Any, consistency)))
    assert counts["substitute_refusals_own_text"] == 1
    assert counts["substitute_placeholders_after_redraw"] == 1


@pytest.mark.parametrize("consistency", ["record", "session"])
def test_two_spellings_of_one_value_count_once(consistency: str) -> None:
    frame = _frame(("Alice met ALICE near Carol's house.", [("Alice", FN), ("ALICE", FN)]))
    model = _Model({"Alice": "Carol", "ALICE": "CAROL"}, {"Alice": "carol"})
    _, counts = _run(frame, model, method=Substitute(consistency=cast(Any, consistency)))
    assert counts["substitute_refusals_own_text"] == 1
    assert counts["substitute_placeholders_after_redraw"] == 1
