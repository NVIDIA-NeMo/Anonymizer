# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Substitute refuses a substitute equal to an identifier another record reports only inside a longer span.

Record A reports an account number in one of five shapes: alone, listed by value inside an address span, as a span
nested in the address, or as a second label on its own span. Record B's model reply equals A's account number. B gets a
placeholder in every shape, in record mode, under a stable Session and on the next call after a Session restore; A's
output, the offered request lines and the single map request per call do not change."""

from __future__ import annotations

from typing import Any, cast

import pandas as pd
import pytest

from anonymizer.config.anonymizer_config import AnonymizerConfig, TextRecord, TextRecordsInput
from anonymizer.config.replace_strategies import Substitute
from anonymizer.engine.constants import (
    COL_DETECTED_CLAIMS,
    COL_ENTITIES_BY_VALUE,
    COL_ENTITIES_FOR_REPLACE,
    COL_FINAL_ENTITIES,
    COL_REPLACEMENT_MAP,
    COL_SLOTS_FOR_REPLACE,
    COL_TEXT,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.detect_step import DetectState, detect_step
from anonymizer.engine.detection.result import DetectedSpan, DetectionFrame, DetectorResult, DetectorRow
from anonymizer.engine.graph_core.authoring import GraphScope, ProtectionGraph, Workflow
from anonymizer.engine.graph_core.execution import prepare, protect
from anonymizer.engine.graph_core.session import Session
from anonymizer.engine.ndd.backend import BackendRun
from anonymizer.engine.protection_policy import RepeatHandling
from anonymizer.engine.replace.llm_replace_workflow import _call_identifiers
from anonymizer.engine.schemas import EntitiesByValueSchema
from anonymizer.graph import SessionSnapshot
from anonymizer.interface.anonymizer import Anonymizer
from tests.engine.slot_answers import by_id

A_TEXT = "Apt ZX9917"
B_TEXT = "QR3344"
UNIT = DetectedSpan(4, 10, "account_number", "ZX9917")
ADDRESS = DetectedSpan(0, 10, "street_address", "Apt ZX9917")
CITY = DetectedSpan(4, 10, "city", "ZX9917")

# shape -> (A's spans, A's listed pairs, A's output, the values offered for A)
SHAPES: dict[str, tuple[tuple[DetectedSpan, ...], tuple[tuple[str, str], ...], str, list[str]]] = {
    "alone": ((UNIT,), (), "Apt AB0001", ["ZX9917"]),
    "listed inside an address": ((ADDRESS,), (("ZX9917", "account_number"),), "Unit 4410", ["Apt ZX9917"]),
    "nested in an address": ((ADDRESS, UNIT), (), "Unit 4410", ["Apt ZX9917"]),
    "same span, city first": ((CITY, UNIT), (), "Apt AB0001", ["ZX9917"]),
    "same span, account number first": ((UNIT, CITY), (), "Apt AB0001", ["ZX9917"]),
}
REPLIES = {"QR3344": "ZX9917", "Apt ZX9917": "Unit 4410", "ZX9917": "AB0001"}


class _Backend:
    """Answers each map request from ``replies``; records the values offered per row of each request."""

    def __init__(self, replies: dict[str, str]) -> None:
        self.replies = replies
        self.offered: list[list[list[str]]] = []

    def run(self, dataframe: pd.DataFrame, **_: Any) -> BackendRun:
        out = dataframe.copy()
        rows: list[list[dict[str, Any]]]
        if COL_SLOTS_FOR_REPLACE in out.columns:  # record mode's per-slot request: answered by id (``by_id``)
            rows = [
                [{"value": line["value"], "labels": str(line["labels_str"]).split(", ")} for line in lines]
                for lines in out[COL_SLOTS_FOR_REPLACE]
            ]
        else:
            rows = list(out[COL_ENTITIES_FOR_REPLACE])
        self.offered.append([[e["value"] for e in entities] for entities in rows])
        out[COL_REPLACEMENT_MAP] = [
            {
                "replacements": [
                    {
                        "original": e["value"],
                        "label": label,
                        "synthetic": self.replies.get(e["value"], "Q" + e["value"]),
                    }
                    for e in entities
                    for label in e["labels"]
                ]
            }
            for entities in rows
        ]
        return BackendRun(by_id(out), [], tuple(range(len(out))), len(out))


class _Detector:
    """Reports ``spans[text]`` and ``listed[text]`` for each record."""

    def __init__(self, spans: dict[str, tuple[DetectedSpan, ...]], listed: dict[str, tuple[tuple[str, str], ...]]):
        self.spans = spans
        self.listed = listed

    def run(self, dataframe: pd.DataFrame, **_: Any) -> DetectorResult:
        return DetectorResult(
            rows=tuple(
                DetectorRow(str(rid), self.spans[text], self.listed.get(text, ()))
                for rid, text in zip(dataframe[RECORD_ID_COLUMN], dataframe[COL_TEXT])
            )
        )


def _run(
    detector: _Detector, replies: dict[str, str], records: list[tuple[str, str]], session: Session | None
) -> tuple[dict[str, tuple[str, bool]], _Backend]:
    anonymizer = Anonymizer(detection_workflow=detector)
    backend = _Backend(replies)
    cast(Any, anonymizer._replace_runner)._llm_workflow._backend = backend
    data = TextRecordsInput(records=[TextRecord(id=rid, text=text) for rid, text in records])
    result = anonymizer.run(config=AnonymizerConfig(replace=Substitute()), data=data, session=session)
    assert not result.failed_records
    column = next(c for c in result.dataframe.columns if c.endswith("_replaced"))
    out = {}
    for i, rid in enumerate(result.dataframe["id"]):
        placeholder = any(r.placeholder for r in result.replacement_map(i))
        assert result.outcome(i).qualification == "met"
        out[rid] = (result.dataframe[column].iloc[i], placeholder)
    return out, backend


def _shape_detector(shape: str) -> _Detector:
    spans, listed, _, _ = SHAPES[shape]
    return _Detector({A_TEXT: spans, B_TEXT: (DetectedSpan(0, 6, "account_number", "QR3344"),)}, {A_TEXT: listed})


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("stable", [False, True], ids=["record", "stable"])
def test_b_is_refused_a_substitute_equal_to_a_inner_identifier(shape: str, stable: bool) -> None:
    _, _, a_output, a_offered = SHAPES[shape]
    session = Session(stable_replacements=True) if stable else None
    out, backend = _run(_shape_detector(shape), REPLIES, [("A", A_TEXT), ("B", B_TEXT)], session)
    assert out["A"] == (a_output, False)
    b_output, b_placeholder = out["B"]
    assert b_placeholder and b_output.startswith("[SUBSTITUTE_ACCOUNT_NUMBER")
    assert backend.offered == [[a_offered, ["QR3344"]]]


@pytest.mark.parametrize("shape", list(SHAPES))
def test_the_call_after_a_restore_reuses_the_stored_placeholder(shape: str) -> None:
    session = Session(stable_replacements=True)
    first, _ = _run(_shape_detector(shape), REPLIES, [("A", A_TEXT), ("B", B_TEXT)], session)
    snapshot = session.snapshot().to_bytes()
    restored = Session.restore(SessionSnapshot.from_bytes(snapshot))
    assert restored.snapshot().to_bytes() == snapshot
    out, backend = _run(_shape_detector(shape), {"QR3344": "NEW1111"}, [("B", B_TEXT)], restored)
    assert out["B"] == first["B"]
    assert out["B"][1]
    assert len(backend.offered) <= 1


def _at(text: str, value: str, label: str) -> DetectedSpan:
    start = text.index(value)
    return DetectedSpan(start, start + len(value), label, value)


EMAIL_TEXT = "Write to me at kim.lee@example.org before Friday"
PHONE_TEXT = "12 Elm Rd tel 555 0199"
TAX_TEXT = "Acme TX77341 Holdings"
NAME_TEXT = "Dana Whitlock Foundation"
# case -> (A's text, A's spans, B's text, B's spans, replies)
CLASSES: dict[str, tuple[str, tuple[DetectedSpan, ...], str, tuple[DetectedSpan, ...], dict[str, str]]] = {
    "email inside a sentence-length span": (
        EMAIL_TEXT,
        (_at(EMAIL_TEXT, EMAIL_TEXT, "unique_id"), _at(EMAIL_TEXT, "kim.lee@example.org", "email")),
        "pat.ray@example.net",
        (DetectedSpan(0, 19, "email", "pat.ray@example.net"),),
        {"pat.ray@example.net": "kim.lee@example.org"},
    ),
    "phone inside an address": (
        PHONE_TEXT,
        (_at(PHONE_TEXT, PHONE_TEXT, "street_address"), _at(PHONE_TEXT, "555 0199", "phone_number")),
        "555 0142",
        (DetectedSpan(0, 8, "phone_number", "555 0142"),),
        {"555 0142": "555 0199"},
    ),
    "tax id inside an organisation name": (
        TAX_TEXT,
        (_at(TAX_TEXT, TAX_TEXT, "organization_name"), _at(TAX_TEXT, "TX77341", "tax_id")),
        "TX55120",
        (DetectedSpan(0, 7, "tax_id", "TX55120"),),
        {"TX55120": "TX77341"},
    ),
    "first and last name inside an organisation name": (
        NAME_TEXT,
        (
            _at(NAME_TEXT, NAME_TEXT, "organization_name"),
            _at(NAME_TEXT, "Dana", "first_name"),
            _at(NAME_TEXT, "Whitlock", "last_name"),
        ),
        "Rory Penn",
        (DetectedSpan(0, 9, "full_name", "Rory Penn"),),
        {"Rory Penn": "Dana Whitlock"},
    ),
}


@pytest.mark.parametrize("case", list(CLASSES))
@pytest.mark.parametrize("stable", [False, True], ids=["record", "stable"])
def test_an_identifier_inside_a_longer_span_is_refused_to_another_record(case: str, stable: bool) -> None:
    a_text, a_spans, b_text, b_spans, replies = CLASSES[case]
    detector = _Detector({a_text: a_spans, b_text: b_spans}, {})
    session = Session(stable_replacements=True) if stable else None
    out, backend = _run(detector, replies, [("A", a_text), ("B", b_text)], session)
    assert out["A"][0] != a_text
    assert out["B"][1], out["B"]
    assert len(backend.offered) == 1
    for value in replies.values():
        assert value not in out["B"][0]


def test_a_record_own_substitute_holding_its_own_inner_value_is_refused() -> None:
    """The intended new effect: A's address may not be replaced by text that still holds A's account number."""
    detector = _shape_detector("nested in an address")
    out, backend = _run(detector, {"Apt ZX9917": "Unit ZX9917"}, [("A", A_TEXT)], None)
    assert "ZX9917" not in out["A"][0]
    assert out["A"][1]
    assert backend.offered == [[["Apt ZX9917"]]]


def test_a_span_claim_alone_makes_its_value_a_call_identifier() -> None:
    """A detector that returns spans and no by-value column: the nested account number is only in the claims' spans,
    not in the rebuilt view nor the claims' by-value pairs, and still counts as an identifier of the call."""
    frame = pd.DataFrame({COL_TEXT: [A_TEXT], RECORD_ID_COLUMN: ["r0"]})
    spans = [
        {"value": "Apt ZX9917", "label": "street_address", "start_position": 0, "end_position": 10},
        {"value": "ZX9917", "label": "account_number", "start_position": 4, "end_position": 10},
    ]

    def detect(df: pd.DataFrame) -> DetectionFrame:
        return DetectionFrame(df.assign(**{COL_FINAL_ENTITIES: [{"entities": spans}]}), [], (0,))

    scope = GraphScope()
    targets = tuple(scope.datum(t) for t in frame[COL_TEXT])
    state = DetectState()
    step = detect_step(frame, detect, state, repeats=RepeatHandling.FAIL)
    protect(prepare(ProtectionGraph(scope, targets), Workflow("w", (step,))))
    detected = state.detection.frame.dataframe
    view = EntitiesByValueSchema.from_raw(detected[COL_ENTITIES_BY_VALUE][0])
    assert [e.value for e in view.entities_by_value] == ["Apt ZX9917"]
    assert detected[COL_DETECTED_CLAIMS][0]["entities_by_value"] == []
    assert "ZX9917" in _call_identifiers(detected, [view])


@pytest.mark.parametrize("stable", [False, True], ids=["record", "stable"])
@pytest.mark.parametrize(("first", "second"), [("Whit", "Whitlock"), ("Whitlock", "Whit")])
def test_each_nested_surname_restricts_the_call(stable: bool, first: str, second: str) -> None:
    # Both intervals begin at the same offset, inside a longer span. The later claim must not hide the first.
    detector = _Detector(
        {
            NAME_TEXT: (
                _at(NAME_TEXT, NAME_TEXT, "city"),
                _at(NAME_TEXT, "Dana", "first_name"),
                _at(NAME_TEXT, first, "last_name"),
                _at(NAME_TEXT, second, "last_name"),
            ),
            "Rory Penn": (_at("Rory Penn", "Rory Penn", "full_name"),),
        },
        {},
    )
    session = Session(stable_replacements=True) if stable else None
    answer = f"Dana {first}"
    out, _ = _run(detector, {"Rory Penn": answer}, [("A", NAME_TEXT), ("B", "Rory Penn")], session)
    assert out["B"][1]
    assert answer not in out["B"][0]
