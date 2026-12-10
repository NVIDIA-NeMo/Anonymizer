# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Substitute never gives a record another record's full name or identifier: a substitute holding a value of the call's
x-identifier set (``_call_identifiers``) falls back to a placeholder, in record and session modes; a single-word name
from another record and a quasi-identifier stay usable."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from anonymizer.config.models import ReplaceModelSelection
from anonymizer.engine.constants import (
    COL_ENTITIES_BY_VALUE,
    COL_FINAL_ENTITIES,
    COL_REPLACEMENT_MAP,
    COL_TEXT,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.graph_core.session import Session
from anonymizer.engine.ndd.adapter import WorkflowRunResult
from anonymizer.engine.replace.llm_replace_workflow import LlmReplaceWorkflow, _call_identifiers, _identifying
from anonymizer.engine.schemas import EntitiesByValueSchema
from tests.engine import test_replace_session as trs
from tests.engine.test_replace_session import _protect

MARK_ORDER_NAME = "Mira\U0001d16d\u093a\u1b44 Smith"  # normalizing it twice reorders its marks
EXTRA = {
    "Erin Quill": "first_name",
    MARK_ORDER_NAME: "first_name",
    "carol@example.com": "email",
    "W3916020": "order_id",
    "Dr.": "title",
}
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
        (MARK_ORDER_NAME, MARK_ORDER_NAME),
        ("W3916020", "[SUBSTITUTE_W3916020_1]"),
    ],
    ids=["multi-token-name", "email", "contains", "unmapped-id", "mark-order-name", "placeholder-shaped"],
)
def test_another_records_identifier_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stable: bool, other: str, proposal: str
) -> None:
    _labels(monkeypatch, EXTRA)
    proposals = {
        "Alice": proposal,
        other: "Bob" if EXTRA[other] == "first_name" else "x@y.org" if "@" in other else "W1111111",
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
        ("マイケル", "first_name", False),
        ("マイケル・ジョーダン", "first_name", True),
        ("type 2 diabetes", "medical_condition", False),
        ("****", "password", True),
        ("Sofia Hernandez", "full_name", True),
        ("New York City", "city", False),
        ("Acme Holdings", "company_name", False),
    ],
)
def test_the_scope_rule(value: str, label: str, expected: bool) -> None:
    assert _identifying(value, label) is expected


@pytest.mark.parametrize(
    ("value", "label", "expected"),
    [
        # A custom label: a token of four or more characters with a digit, or two words under a label ending in name.
        ("W3916020", "case_id", True),
        ("jdoe_42", "case_id", True),
        ("555 0199", "case_id", True),
        ("type 2 diabetes", "case_id", False),
        ("24 years old", "case_id", False),
        ("Room 12", "case_id", False),
        ("Rex Barker", "pet_name", True),
        ("Rex", "pet_name", False),
        ("type 2 diabetes", "diagnosis", False),
        # A name label: two words, or a token of four or more characters with a digit.
        ("jdoe_42", "user_name", True),
        ("jdoe42", "user_name", True),  # one token: refused by the ID clause alone
        ("jd4", "user_name", False),
        ("Anna", "first_name", False),
        ("Anna Maria", "first_name", True),
        ("Quill 2024", "last_name", True),
        ("Room 12", "first_name", True),  # two words; the name rule keeps its two-word clause
    ],
)
def test_the_custom_and_name_label_rule(value: str, label: str, expected: bool) -> None:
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


def test_a_records_own_first_and_last_name_is_refused_as_another_values_substitute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _labels(monkeypatch, {"Erin": "first_name", "Quill": "last_name"})
    proposals = {"Erin": "Zed", "Quill": "Stone", "Bob": "Erin Quill"}
    output = _protect(tmp_path, ["Erin Quill met Bob."], proposals)
    assert list(output["text_replaced"]) == ["Zed Stone met [SUBSTITUTE_FIRST_NAME_1]."]


def test_a_held_substitute_that_is_another_records_identifier_falls_back_within_the_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _labels(monkeypatch, {"Erin Quill": "first_name"})
    session = Session(stable_replacements=True)
    first = _protect(tmp_path, ["Alice lives here."], {"Alice": "Erin Quill"}, session)
    second = _protect(
        tmp_path, ["Alice is back.", "Erin Quill is new."], {"Alice": "Fay", "Erin Quill": "Gus Hale"}, session
    )
    third = _protect(tmp_path, ["Alice again."], {"Alice": "Hal"}, session)
    assert list(first["text_replaced"]) == ["Erin Quill lives here."]
    assert list(second["text_replaced"]) == ["Fay is back.", "Gus Hale is new."]
    # Across calls the held substitute is still reused: a later call has no record holding "Erin Quill".
    assert list(third["text_replaced"]) == ["Erin Quill again."]


def test_a_placeholder_held_from_an_earlier_call_is_reused_as_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _labels(monkeypatch, {"Erin Quill": "first_name"})
    session = Session(stable_replacements=True)
    first = _protect(tmp_path, ["Alice lives here."], {"Alice": "Alice"}, session)
    second = _protect(
        tmp_path, ["Alice is back.", "Erin Quill is new."], {"Alice": "Fay", "Erin Quill": "Gus Hale"}, session
    )
    assert list(first["text_replaced"]) == ["[SUBSTITUTE_FIRST_NAME_1] lives here."]
    assert list(second["text_replaced"]) == ["[SUBSTITUTE_FIRST_NAME_1] is back.", "Gus Hale is new."]


def test_a_placeholder_held_from_an_earlier_call_that_holds_a_call_identifier_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A user name spelled like the placeholder's token: "[SUBSTITUTE_FIRST_NAME_1]" holds "FIRST_NAME_1" as a whole
    # word, so in the call that has that user name the held placeholder is refused like any held value and the record
    # takes its own proposal; the Session keeps the placeholder for later calls.
    _labels(monkeypatch, {"FIRST_NAME_1": "user_name"})
    session = Session(stable_replacements=True)
    first = _protect(tmp_path, ["Alice lives here."], {"Alice": "Alice"}, session)
    second = _protect(
        tmp_path, ["Alice is back.", "Login FIRST_NAME_1 used."], {"Alice": "Fay", "FIRST_NAME_1": "user_9"}, session
    )
    third = _protect(tmp_path, ["Alice again."], {"Alice": "Hal"}, session)
    assert list(first["text_replaced"]) == ["[SUBSTITUTE_FIRST_NAME_1] lives here."]
    assert list(second["text_replaced"]) == ["Fay is back.", "Login user_9 used."]
    assert list(third["text_replaced"]) == ["[SUBSTITUTE_FIRST_NAME_1] again."]


def test_rewrites_map_only_path_does_not_use_the_call_set() -> None:
    texts = ["Alice lives here.", "Erin Quill lives here."]
    pairs = [("Alice", "first_name"), ("Erin Quill", "first_name")]
    frame = pd.DataFrame(
        {
            RECORD_ID_COLUMN: ["r0", "r1"],
            COL_TEXT: texts,
            COL_FINAL_ENTITIES: [
                {"entities": [{"value": v, "label": label, "start_position": 0, "end_position": len(v)}]}
                for v, label in pairs
            ],
            COL_ENTITIES_BY_VALUE: [{"entities_by_value": [{"value": v, "labels": [label]}]} for v, label in pairs],
        }
    )
    proposals = {"Alice": "Erin Quill", "Erin Quill": "Bob"}

    def generate(df: pd.DataFrame, **_: object) -> WorkflowRunResult:
        out = df.copy()
        out[COL_REPLACEMENT_MAP] = [
            {"replacements": [{"original": v, "label": "first_name", "synthetic": proposals[v]}]}
            for v in ("Alice" if t.startswith("Alice") else "Erin Quill" for t in out[COL_TEXT])
        ]
        return WorkflowRunResult(dataframe=out, failed_records=[])

    adapter = Mock()
    adapter.run_workflow.side_effect = generate
    selection = ReplaceModelSelection(replacement_generator="stub")
    result = LlmReplaceWorkflow(adapter=adapter).generate_map_only(frame, model_configs=[], selected_models=selection)
    synthetics = [m["replacements"][0]["synthetic"] for m in result.dataframe[COL_REPLACEMENT_MAP]]
    assert synthetics == ["Erin Quill", "Bob"]
