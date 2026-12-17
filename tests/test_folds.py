# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The text folds have one home (``anonymizer.folds``), and moving them there left every Hash token as it was."""

from __future__ import annotations

import pytest

from anonymizer.config.replace_strategies import Hash
from anonymizer.folds import value_key


@pytest.mark.parametrize(
    ("text", "token"),
    [
        ("Alice", "<HASH_FIRST_NAME_7ea90e365a1d>"),
        ("  ALICE \n", "<HASH_FIRST_NAME_7ea90e365a1d>"),
        ("  ACME  Corp ", "<HASH_FIRST_NAME_3123432cf9ca>"),
        ("Straße", "<HASH_FIRST_NAME_daa56ec665b6>"),
    ],
)
def test_hash_tokens_are_pinned(text: str, token: str) -> None:
    assert Hash(key="pinned-key").replace(text=text, label="first_name") == token


_FOLD_CORPUS = [
    "Alice",
    "  ALICE \n",
    "  ACME  Corp ",
    "Mary\nJane",
    "Mary Jane",
    "a\x1cb",
    "Straße",
    "İstanbul",
    "ΣΊΣΥΦΟΣ",
    "José",
    "José",
    "An­a",
    "田中 太郎",
    "สมชาย",
    "ＡＢＣ",
    "",
    "   ",
]


@pytest.mark.parametrize("value", _FOLD_CORPUS)
def test_caseless_matching_uses_the_value_key_fold(value: str) -> None:
    """``MatchMode.CASELESS`` keys a value by ``value_key`` up to case: the key keeps case (a matcher key always
    does) and the search folds it, so the two agree on the whitespace class and on every other character."""
    from anonymizer.engine.value_matching import MatchMode, matcher

    assert matcher(MatchMode.CASELESS).key(value).casefold() == value_key(value)


def test_caseless_matching_keeps_short_codes_cased_where_value_key_does_not() -> None:
    """The one place the two differ: ``is_short_code`` values ("ID") keep their case in the search, as in
    ``FOLDED``, so "ID" is not a literal of "an id"; ``value_key`` folds them like any value."""
    from anonymizer.engine.value_matching import MatchMode, matcher

    rule = matcher(MatchMode.CASELESS)
    assert value_key("ID") == value_key("id")
    assert not rule.match(["ID"], "show an id", "")[rule.key("ID")].source
    assert rule.match(["ID"], "show an ID", "")[rule.key("ID")].source
