# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A record dropped for a malformed entity payload still restricts the call's substitutes.

Two classes of returned rows never reach the map request. A row withheld at ``detect`` (``unspanned_value``, a
malformed mention) stays in the detection frame (``test_withheld_record_restricts``). A row whose entity payload is
malformed is dropped before the detect step and fails at ``replace``; this file covers that class, the dropped rows.

Record A's payload is malformed and A fails at ``replace``. Record B's model reply equals A's account number, so B gets
a placeholder, in record mode and under a stable Session. A's claims are read entry by entry: an entry with a value
counts though another entry, or the cell's offsets, are unusable. No map request for B holds A's value, the restriction
holds for the call only and nothing of A reaches the Session snapshot."""

from __future__ import annotations

from typing import Any, cast

import pandas as pd
import pytest
from data_designer.config.models import ModelConfig

from anonymizer.config.models import ReplaceModelSelection
from anonymizer.config.replace_strategies import Substitute
from anonymizer.engine.constants import (
    COL_ADMITTED_CANDIDATES,
    COL_AUGMENTED_CANDIDATES,
    COL_ENTITIES_BY_VALUE,
    COL_FINAL_ENTITIES,
    COL_RECONCILED_CANDIDATES,
    COL_REPLACED_TEXT,
    COL_TEXT,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.result import DetectionFrame
from anonymizer.engine.graph_core.session import Session
from anonymizer.engine.replace.llm_replace_workflow import LlmReplaceWorkflow
from anonymizer.engine.replace.replace_runner import ReplacementResult, ReplacementWorkflow
from anonymizer.graph import SessionSnapshot
from tests.engine.test_inner_identifier_refusal import _Backend

A_TEXT = "Acct ZX9917"
B_TEXT = "QR3344"
REPLIES = {"QR3344": "ZX9917"}
B_ENTITIES = {"entities": [{"value": "QR3344", "label": "account_number", "start_position": 0, "end_position": 6}]}
B_LISTED = {"entities_by_value": [{"value": "QR3344", "labels": ["account_number"]}]}
GOOD_A = {"value": "ZX9917", "label": "account_number", "start_position": 5, "end_position": 11}

# case -> A's entities cell and A's by-value cell; each cell fails a strict parse, and A's value is still claimed
DROPPED: dict[str, tuple[object, object]] = {
    "no label, pairs listed": (
        {"entities": [{**GOOD_A, "label": None}]},
        {"entities_by_value": [{"value": "ZX9917", "labels": ["account_number"]}]},
    ),
    "no label, nothing listed": ({"entities": [{**GOOD_A, "label": None}]}, None),
    "one bad entry beside a good one": (
        {"entities": [{"value": "Acct", "label": None, "start_position": 0, "end_position": 4}, GOOD_A]},
        None,
    ),
    "unusable offsets": ({"entities": [{**GOOD_A, "start_position": "five"}]}, None),
    "entities not a list, pairs listed": (
        '{"entities": "unreadable"}',
        '{"entities_by_value": [{"value": "ZX9917", "labels": ["account_number"]}]}',
    ),
}


def _frame(a_entities: object, a_listed: object) -> pd.DataFrame:
    return pd.DataFrame(
        {
            COL_TEXT: [A_TEXT, B_TEXT],
            COL_FINAL_ENTITIES: [a_entities, B_ENTITIES],
            COL_ENTITIES_BY_VALUE: [a_listed, B_LISTED],
            RECORD_ID_COLUMN: ["A", "B"],
        }
    )


def _workflow(backend: _Backend) -> ReplacementWorkflow:
    llm_workflow = LlmReplaceWorkflow(adapter=cast(Any, None))
    cast(Any, llm_workflow)._backend = backend
    return ReplacementWorkflow(llm_workflow=llm_workflow)


def _detect(frame: pd.DataFrame, positions: tuple[int, ...] | None = None) -> Any:
    def detect(df: pd.DataFrame) -> DetectionFrame:
        return DetectionFrame(frame, [], positions if positions is not None else tuple(range(len(frame))))

    return detect


def _in_graph(
    frame: pd.DataFrame,
    backend: _Backend,
    session: Session | None,
    models: tuple[list[ModelConfig], ReplaceModelSelection],
) -> ReplacementResult:
    return _workflow(backend).run_with_detection(
        frame[[COL_TEXT, RECORD_ID_COLUMN]],
        detect=_detect(frame),
        replace_method=Substitute(),
        model_configs=models[0],
        selected_models=models[1],
        session=session,
    )


def _outputs(result: ReplacementResult) -> dict[str, str]:
    return dict(zip(result.dataframe[RECORD_ID_COLUMN], result.dataframe[COL_REPLACED_TEXT]))


def _offered(backend: _Backend) -> list[str]:
    return [value for request in backend.offered for row in request for value in row]


@pytest.fixture
def models(
    stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> tuple[list[ModelConfig], ReplaceModelSelection]:
    return stub_model_configs, stub_replace_model_selection


@pytest.mark.parametrize("case", list(DROPPED))
@pytest.mark.parametrize("stable", [False, True], ids=["record", "stable"])
def test_a_dropped_record_fails_at_replace_and_still_refuses_its_value_to_another_record(
    case: str, stable: bool, models: tuple[list[ModelConfig], ReplaceModelSelection]
) -> None:
    backend = _Backend(REPLIES)
    session = Session(stable_replacements=True) if stable else None
    result = _in_graph(_frame(*DROPPED[case]), backend, session, models)
    assert [(f.record_id, f.step) for f in result.failed_records] == [("A", "replace")]
    out = _outputs(result)
    assert list(out) == ["B"]
    assert out["B"].startswith("[SUBSTITUTE_ACCOUNT_NUMBER")
    assert "ZX9917" not in _offered(backend)  # A's value reaches the fold and the checks, never a map request


@pytest.mark.parametrize("pre_detected", [False, True], ids=["detection", "pre-detected"])
@pytest.mark.parametrize("stable", [False, True], ids=["record", "stable"])
@pytest.mark.parametrize(
    ("cell", "blocked", "failures"),
    [
        ("not json {", True, [("A", "replace")]),
        ({"entities": []}, False, []),
        (
            {"entities": [{**GOOD_A, "value": "AB7700"}, {"value": 5}]},
            False,
            [("A", "replace")],
        ),
    ],
    ids=["unreadable", "answered-empty", "salvaged-different-identifier"],
)
def test_only_a_malformed_row_without_usable_claims_falls_back_to_its_text(
    pre_detected: bool,
    stable: bool,
    cell: object,
    blocked: bool,
    failures: list[tuple[str, str]],
    models: tuple[list[ModelConfig], ReplaceModelSelection],
) -> None:
    backend = _Backend(REPLIES)
    session = Session(stable_replacements=True) if stable else None
    frame = _frame(cell, None)
    if pre_detected:
        result = _workflow(backend).run(
            frame,
            replace_method=Substitute(),
            model_configs=models[0],
            selected_models=models[1],
            session=session,
        )
    else:
        result = _in_graph(frame, backend, session, models)
    assert [(f.record_id, f.step) for f in result.failed_records] == failures
    out = _outputs(result)["B"]
    if blocked:
        assert out.startswith("[SUBSTITUTE_ACCOUNT_NUMBER")
    else:
        assert out == "ZX9917"
    assert "ZX9917" not in _offered(backend)


@pytest.mark.parametrize("pre_detected", [False, True], ids=["detection", "pre-detected"])
@pytest.mark.parametrize("stable", [False, True], ids=["record", "stable"])
@pytest.mark.parametrize("due", [False, True], ids=["outside-preview", "inside-preview"])
def test_preview_malformed_guard_uses_due_position_and_input_text(
    pre_detected: bool, stable: bool, due: bool, models: tuple[list[ModelConfig], ReplaceModelSelection]
) -> None:
    source = _frame("not json {", None).iloc[[1, 0]].reset_index(drop=True)
    workflow = _workflow(_Backend(REPLIES))
    kwargs: dict[str, Any] = dict(
        replace_method=Substitute(),
        model_configs=models[0],
        selected_models=models[1],
        preview_num_records=2 if due else 1,
        session=Session(stable_replacements=True) if stable else None,
    )
    if pre_detected:
        result = workflow.run(source, **kwargs)
    else:
        returned = source.iloc[::-1].reset_index(drop=True)
        returned.loc[0, COL_TEXT] = "different returned text"
        result = workflow.run_with_detection(
            source[[COL_TEXT, RECORD_ID_COLUMN]],
            detect=_detect(returned, (1, 0)),
            **kwargs,
        )
    out = _outputs(result)["B"]
    if due:
        assert out.startswith("[SUBSTITUTE_ACCOUNT_NUMBER")
    else:
        assert out == "ZX9917"


@pytest.mark.parametrize(
    "a_entities",
    [
        {"entities": [{**GOOD_A, "label": None}]},
        # straddling spans: well formed, but unsound once nested spans collapse
        {
            "entities": [
                {"value": "Acct ZX", "label": "street_address", "start_position": 0, "end_position": 7},
                GOOD_A,
            ]
        },
    ],
    ids=["malformed", "unsound"],
)
@pytest.mark.parametrize("stable", [False, True], ids=["record", "stable"])
def test_a_record_dropped_before_a_detected_frame_is_replaced_still_restricts(
    a_entities: object, stable: bool, models: tuple[list[ModelConfig], ReplaceModelSelection]
) -> None:
    """``ReplacementWorkflow.run`` on a frame detected outside the graph drops the same rows first."""
    backend = _Backend(REPLIES)
    session = Session(stable_replacements=True) if stable else None
    result = _workflow(backend).run(
        _frame(a_entities, None),
        replace_method=Substitute(),
        model_configs=models[0],
        selected_models=models[1],
        session=session,
    )
    assert [(f.record_id, f.step) for f in result.failed_records] == [("A", "replace")]
    out = _outputs(result)
    assert list(out) == ["B"]
    assert out["B"].startswith("[SUBSTITUTE_ACCOUNT_NUMBER")
    assert "ZX9917" not in _offered(backend)


def test_a_dropped_record_reaches_no_session_snapshot_and_no_later_call(
    models: tuple[list[ModelConfig], ReplaceModelSelection],
) -> None:
    """Call scope: nothing of A is stored, live or restored. Under a stable Session B's refused first proposal stays
    B's assignment on a later call without A (today's pair fold, left for the Session work); a call without a Session
    and without A releases B's proposal."""
    session = Session(stable_replacements=True)
    first = _in_graph(_frame("not json {", None), _Backend(REPLIES), session, models)
    placeholder = _outputs(first)["B"]
    assert placeholder.startswith("[SUBSTITUTE_ACCOUNT_NUMBER")
    saved = session.snapshot().to_bytes()
    assert b"ZX9917" not in saved
    restored = Session.restore(SessionSnapshot.from_bytes(saved))
    assert b"ZX9917" not in restored.snapshot().to_bytes()
    alone = _frame(*DROPPED["no label, pairs listed"]).iloc[[1]].reset_index(drop=True)
    later = _in_graph(alone, _Backend(REPLIES), restored, models)
    assert _outputs(later) == {"B": placeholder}
    assert b"ZX9917" not in restored.snapshot().to_bytes()
    unrestricted = _in_graph(alone, _Backend(REPLIES), None, models)
    assert _outputs(unrestricted) == {"B": "ZX9917"}


@pytest.mark.parametrize("stable", [False, True], ids=["record", "stable"])
def test_the_fold_gets_one_inventory_of_ready_withheld_and_dropped_claims_in_input_order(
    stable: bool, models: tuple[list[ModelConfig], ReplaceModelSelection], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The detector returns its rows in reverse. The index includes the ready rows' values, the dropped
    row's and the withheld row's, ordered by input position rather than by class."""
    seen: list[tuple[str, ...]] = []
    from anonymizer.engine.replace import route

    prepare = route.SessionPlan.prepare

    def spy(plan: route.SessionPlan, *args: Any, **kwargs: Any) -> Any:
        seen.append(plan.identifiers.values)
        return prepare(plan, *args, **kwargs)

    monkeypatch.setattr(route.SessionPlan, "prepare", spy)
    plan = route.plan_uses

    def slot_spy(*args: Any, **kwargs: Any) -> Any:  # record mode's per-slot path (#513)
        seen.append(tuple(kwargs["call_identifiers"].values))
        return plan(*args, **kwargs)

    monkeypatch.setattr(route, "plan_uses", slot_spy)

    def span(value: str, start: int = 0) -> dict[str, object]:
        return {"value": value, "label": "account_number", "start_position": start, "end_position": start + 6}

    frame = pd.DataFrame(
        {
            COL_TEXT: ["ID1111", "ID2222", "ID3333 or ID3333", "ID4444"],
            COL_FINAL_ENTITIES: [
                {"entities": [span("ID1111")]},
                {"entities": [{**span("ID2222"), "label": None}]},  # dropped: malformed payload
                {"entities": [span("ID3333")]},  # withheld at detect: the repeat is unspanned
                {"entities": [span("ID4444")]},
            ],
            RECORD_ID_COLUMN: ["R1", "R2", "R3", "R4"],
        }
    )
    reversed_frame = frame.iloc[::-1].reset_index(drop=True)
    result = _workflow(_Backend({})).run_with_detection(
        frame[[COL_TEXT, RECORD_ID_COLUMN]],
        detect=_detect(reversed_frame, (3, 2, 1, 0)),
        replace_method=Substitute(),
        model_configs=models[0],
        selected_models=models[1],
        session=Session(stable_replacements=True) if stable else None,
    )
    assert sorted((f.record_id, f.step) for f in result.failed_records) == [("R2", "replace"), ("R3", "detect")]
    assert seen == [("ID1111", "ID2222", "ID3333", "ID4444")]


NAME_ENTRY = {"value": "Alice Stone", "start_position": 0, "end_position": 11}


@pytest.mark.parametrize(
    ("entry", "refused"),
    [
        ({**NAME_ENTRY, "label": None}, True),
        (NAME_ENTRY, True),  # no label key
        ({**NAME_ENTRY, "label": ""}, True),
        ({**NAME_ENTRY, "label": "first_name"}, True),  # control: a usable label
        ({"value": "Alice", "label": None, "start_position": 0, "end_position": 5}, True),  # entire-text fallback
    ],
    ids=["label None", "label missing", "label empty", "control first_name", "one word"],
)
@pytest.mark.parametrize("stable", [False, True], ids=["record", "stable"])
def test_a_dropped_value_without_a_usable_label_counts_with_two_words_or_an_id_token(
    entry: dict[str, object], refused: bool, stable: bool, models: tuple[list[ModelConfig], ReplaceModelSelection]
) -> None:
    """A dropped Record's entry whose own label is unusable counts when its value has two or more words or an ID-like
    token; under a usable label the label's rule applies. With no usable claim the input text restricts the call."""
    value = str(entry["value"])
    malformed = {"entities": [entry, {"value": 5}]}  # the second entry fails the strict parse
    backend = _Backend({"QR3344": value})
    session = Session(stable_replacements=True) if stable else None
    frame = _frame(malformed, None)
    frame.loc[0, COL_TEXT] = "Alice Stone"
    result = _in_graph(frame, backend, session, models)
    assert [(f.record_id, f.step) for f in result.failed_records] == [("A", "replace")]
    out = _outputs(result)["B"]
    assert out.startswith("[SUBSTITUTE_ACCOUNT_NUMBER") if refused else out == value


def test_a_typed_detector_cannot_hand_over_a_malformed_span(
    models: tuple[list[ModelConfig], ReplaceModelSelection],
) -> None:
    """Through the public ``Anonymizer.run``, a typed custom detector cannot produce a dropped Record: a span with an
    unusable label fails the whole detector result, so no Record of the call is released unrestricted."""
    from anonymizer.config.anonymizer_config import AnonymizerConfig, TextRecord, TextRecordsInput
    from anonymizer.engine.detection.result import DetectedSpan
    from anonymizer.interface.anonymizer import Anonymizer
    from anonymizer.interface.errors import InvalidDetectorResultError
    from tests.engine.test_inner_identifier_refusal import _Detector

    bad = DetectedSpan(5, 11, cast(Any, None), "ZX9917")
    detector = _Detector({A_TEXT: (bad,), B_TEXT: (DetectedSpan(0, 6, "account_number", "QR3344"),)}, {})
    anonymizer = Anonymizer(detection_workflow=detector)
    backend = _Backend(REPLIES)
    cast(Any, anonymizer._replace_runner)._llm_workflow._backend = backend
    data = TextRecordsInput(records=[TextRecord(id="A", text=A_TEXT), TextRecord(id="B", text=B_TEXT)])
    with pytest.raises(InvalidDetectorResultError, match="malformed span 0: label is NoneType"):
        anonymizer.run(config=AnonymizerConfig(replace=Substitute()), data=data)
    assert backend.offered == []


@pytest.mark.parametrize("reconciled", [False, True], ids=["overlap-discarded", "reconciled"])
@pytest.mark.parametrize("stable", [False, True], ids=["record", "stable"])
@pytest.mark.parametrize("evidence", ["complete", "missing-column", "unrelated-conflict"])
def test_a_dropped_row_keeps_admitted_identifier_restrictions(
    reconciled: bool, stable: bool, evidence: str, models: tuple[list[ModelConfig], ReplaceModelSelection]
) -> None:
    frame = _frame("not json {", None)
    frame.loc[0, COL_TEXT] = "xZX9917y xXY8811y"  # text fallback only tests whole words
    account = {
        **GOOD_A,
        "start_position": 1,
        "end_position": 7,
        "source_text_ref": {"record_id": "A", "field_id": COL_TEXT},
        "lineage": [{"detection_result_id": "d", "observation_id": "acct"}],
        "has_fallback_protection": True,
    }
    candidates = [account]
    if evidence == "unrelated-conflict":
        candidates.extend(
            {**account, "value": value, "start_position": 10, "end_position": 16} for value in ("XY8811", "XY8822")
        )
    frame[COL_ADMITTED_CANDIDATES] = [{"candidates": candidates}, None]
    if evidence != "missing-column":
        frame[COL_AUGMENTED_CANDIDATES] = [None, None]
    frame[COL_RECONCILED_CANDIDATES] = [{"candidates": [account]} if reconciled else None, None]
    backend = _Backend(REPLIES)
    session = Session(stable_replacements=True) if stable else None
    result = _in_graph(frame, backend, session, models)
    assert [(f.record_id, f.step) for f in result.failed_records] == [("A", "replace")]
    assert _outputs(result)["B"].startswith("[SUBSTITUTE_ACCOUNT_NUMBER")
    assert "ZX9917" not in _offered(backend)


@pytest.mark.parametrize("proposal", ["ZX9917", "XY8811"], ids=["valid-sibling", "bare-pair"])
@pytest.mark.parametrize("column", [COL_ADMITTED_CANDIDATES, COL_RECONCILED_CANDIDATES])
@pytest.mark.parametrize("dropped", [False, True], ids=["answered", "dropped"])
def test_a_malformed_candidate_cell_only_salvages_validated_entries_on_a_dropped_row(
    proposal: str, column: str, dropped: bool, models: tuple[list[ModelConfig], ReplaceModelSelection]
) -> None:
    frame = _frame("not json {" if dropped else {"entities": []}, None)
    frame.loc[0, COL_TEXT] = "xZX9917y xXY8811y"
    account = {
        **GOOD_A,
        "start_position": 1,
        "end_position": 7,
        "source_text_ref": {"record_id": "A", "field_id": COL_TEXT},
        "lineage": [{"detection_result_id": "d", "observation_id": "acct"}],
        "has_fallback_protection": True,
    }
    frame[COL_ADMITTED_CANDIDATES] = [None, None]
    frame[COL_AUGMENTED_CANDIDATES] = [None, None]
    frame[COL_RECONCILED_CANDIDATES] = [None, None]
    frame[column] = [{"candidates": [account, {"value": "XY8811", "label": "account_number"}]}, None]
    result = _in_graph(frame, _Backend({"QR3344": proposal}), None, models)
    assert [(f.record_id, f.step) for f in result.failed_records] == ([("A", "replace")] if dropped else [])
    out = _outputs(result)["B"]
    if dropped and proposal == "ZX9917":
        assert out.startswith("[SUBSTITUTE_ACCOUNT_NUMBER")
    else:
        assert out == proposal
