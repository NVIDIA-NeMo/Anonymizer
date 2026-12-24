# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact edits refer to one candidate. A bad edit invalidates the complete proposal."""

from __future__ import annotations

import pytest
from data_designer.engine.models.parsers.errors import ParserException
from pydantic import ValidationError

from anonymizer.config.anonymizer_config import Rewrite
from anonymizer.engine.rewrite.repair import _TargetedRepair


def _apply(text: str, *pairs: tuple[str, str]) -> str:
    edits = [{"before": left, "after": right} for left, right in pairs]
    return _TargetedRepair.model_validate({"edits": edits}).apply(text)


def test_simultaneous_quotes_and_unicode_gaps() -> None:
    text = "Farm 🐄 | café 15́\r\nNew place"
    assert _apply(text, ("New place", ""), ("Farm", "New place")) == "New place 🐄 | café 15́\r\n"
    assert _apply("a β c", ("a", ""), ("c", "")) == " β "


@pytest.mark.parametrize(
    ("draft", "pairs"),
    [
        ("banana bread", [("ana", "x")]),
        ("one one two", [("one", "x")]),
        ("one two", [(" ", "x")]),
        ("one two", [("one", "one")]),
        ("one two", [("one", "x"), ("ONE", "y")]),
        ("one two", [("one", "x"), ("ne", "y")]),
        ("one two", [("one", ""), ("two", "x")]),
        ("one two", [("one two", "x")]),
        ("one two.", [("ne two", "x")]),
        ("one two.", [("one tw", "x")]),
        ("one two three", [("one t", "x"), ("o three", "y")]),
        ("one six.", [("o", ""), ("ne", "one")]),
        ("one\ntwo three", [("one\ntwo", "x")]),
        ("one two", [("one", "x\u2028y")]),
        ("one two", [("one", "x\r")]),
        ("一二三", [("三", "四")]),
    ],
)
def test_reject_nonlocal_stale_or_ambiguous_quotes(draft: str, pairs: list[tuple[str, str]]) -> None:
    with pytest.raises(ParserException):
        _apply(draft, *pairs)


def test_opt_in_and_strict_schema() -> None:
    assert "targeted_repair" not in Rewrite().model_dump()
    assert Rewrite.model_validate_json(Rewrite(targeted_repair=True).model_dump_json()).targeted_repair
    with pytest.raises(ValidationError):
        Rewrite.model_validate({"targeted_repair": 1})
    for bad in (
        {"rewritten_text": "full"},
        {"edits": []},
        {"edits": [{"before": "quote", "after": 12}]},
        {"edits": [{"before": "quote", "after": "safe", "position": 0}]},
        {"edits": [{"before": "quote", "after": "safe"}], "rewritten_text": "full"},
    ):
        with pytest.raises(ValidationError):
            _TargetedRepair.model_validate(bad)
