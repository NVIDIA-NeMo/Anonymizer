# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Substitute never gives a record another record's full name or identifier: a substitute holding a value of the call's
x-identifier set (``_call_identifiers``) falls back to a placeholder, in record and session modes; a single-word name
from another record and a quasi-identifier stay usable."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from anonymizer.engine.constants import COL_FINAL_ENTITIES, COL_TEXT
from anonymizer.engine.graph_core.session import Session
from anonymizer.engine.replace.llm_replace_workflow import _call_identifiers, _identifying
from anonymizer.engine.schemas import EntitiesByValueSchema
from tests.engine import test_replace_session as trs
from tests.engine.test_replace_session import _protect

EXTRA = {"Erin Quill": "first_name", "carol@example.com": "email", "W3916020": "order_id", "Dr.": "title"}
MODES = pytest.mark.parametrize("stable", [False, True], ids=["record", "session"])


def _labels(monkeypatch: pytest.MonkeyPatch, extra: dict[str, str]) -> None:
    monkeypatch.setattr(trs, "LABELS", {**trs.LABELS, **extra})


@MODES
@pytest.mark.parametrize(
    ("other", "proposal"),
    [
        ("Erin Quill", "Erin Quill"),
        ("carol@example.com", "carol@example.com"),
        ("Erin Quill", "Zed Erin Quill"),
        ("W3916020", "W3916020"),
    ],
    ids=["multi-token-name", "email", "contains", "unmapped-id"],
)
def test_another_records_identifier_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stable: bool, other: str, proposal: str
) -> None:
    _labels(monkeypatch, EXTRA)
    proposals = {
        "Alice": proposal,
        other: "Bob" if other == "Erin Quill" else "x@y.org" if "@" in other else "W1111111",
    }
    output = _protect(
        tmp_path,
        ["Alice lives here.", f"{other} lives here."],
        proposals,
        session=Session(stable_replacements=True) if stable else None,
    )
    assert list(output["text_replaced"])[0] == "[SUBSTITUTE_FIRST_NAME_1] lives here."


@MODES
def test_another_records_composed_full_name_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stable: bool
) -> None:
    _labels(monkeypatch, {"Erin": "first_name", "Quill": "last_name"})
    proposals = {"Alice": "Erin Quill", "Erin": "Bob", "Quill": "Stone"}
    output = _protect(
        tmp_path,
        ["Alice lives here.", "Erin Quill lives here."],
        proposals,
        session=Session(stable_replacements=True) if stable else None,
    )
    assert list(output["text_replaced"]) == ["[SUBSTITUTE_FIRST_NAME_1] lives here.", "Bob Stone lives here."]


def test_another_records_single_token_name_is_kept(tmp_path: Path) -> None:
    output = _protect(tmp_path, ["Alice lives here.", "Carol lives here."], {"Alice": "Carol", "Carol": "Zed"})
    assert list(output["text_replaced"]) == ["Carol lives here.", "Zed lives here."]


def test_another_records_title_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _labels(monkeypatch, EXTRA)
    proposals = {"Alice": "Dr.", "Dr.": "Prof.", "Bob": "Zed"}
    output = _protect(tmp_path, ["Alice lives here.", "Dr. Bob lives here."], proposals)
    assert list(output["text_replaced"])[0] == "Dr. lives here."


@pytest.mark.parametrize(
    ("value", "label", "expected"),
    [
        ("Patel", "last_name", False),
        ("Ruiz-Castillo", "last_name", True),
        ("Chen-Li", "last_name", True),
        ("O'Brien", "last_name", True),
        ("Dr. Moreno", "last_name", True),
        ("Moreno", "last_name", False),
        ("Helena Ruiz-Castillo", "first_name", True),
        ("J. Smith", "first_name", True),
        ("山田太郎", "first_name", True),
        ("太郎", "first_name", False),
        ("สมชาย ใจดี", "first_name", True),
        ("วิชัย", "first_name", False),
        ("carol@example.com", "email", True),
        ("Oak Lane", "street_address", True),
        ("123", "cvv", False),
        ("1234", "pin", True),
        ("assistant", "user_name", False),
        ("jdoe", "user_name", False),
        ("S", "user_name", False),
        ("jdoe_42", "user_name", True),
        ("W3916020", "order_id", True),
        ("Dr.", "title", False),
        ("Sofia Hernandez", "full_name", True),
        ("New York City", "city", False),
        ("Acme Holdings", "company_name", False),
    ],
)
def test_the_scope_rule(value: str, label: str, expected: bool) -> None:
    assert _identifying(value, label) is expected


def test_composed_names_join_a_first_and_a_last_name_with_only_whitespace_between() -> None:
    text = "Erin  Quill met Ann, Lee and Bo Day."
    names = [("Erin", "first_name"), ("Quill", "last_name"), ("Ann", "first_name"), ("Lee", "last_name")]
    names += [("Bo", "first_name"), ("Day", "last_name")]
    entities = [
        {"value": v, "label": label, "start_position": text.index(v), "end_position": text.index(v) + len(v)}
        for v, label in names
    ]
    frame = pd.DataFrame({COL_TEXT: [text], COL_FINAL_ENTITIES: [{"entities": entities}]})
    by_value = EntitiesByValueSchema.model_validate(
        {"entities_by_value": [{"value": v, "labels": [label]} for v, label in names]}
    )
    assert _call_identifiers(frame, [by_value]) == ("Erin  Quill", "Bo Day")
