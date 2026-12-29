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


def test_a_value_and_its_recasings_share_one_key() -> None:
    """``str.casefold`` keeps the dotless ı (U+0131) apart from "i" though both have the upper case "I"; the value
    key folds it, so a value and its upper, lower or title case are one value. The scan covers every code point: a
    second character like it (in a later Unicode version) fails here."""
    import sys

    assert value_key("Işık") == value_key("IŞIK") == value_key("işik")
    assert value_key("kıl") == value_key("kil")  # the cost: values that differ only by "ı" and "i" are one value
    assert value_key("İlker") != value_key("ILKER")  # the dotted İ is not folded; "İlker".upper() is "İLKER"
    recased_apart = [
        f"U+{point:04X}"
        for point in range(sys.maxunicode + 1)
        for char in [chr(point)]
        if {value_key(char.upper()), value_key(char.lower()), value_key(char.title())} != {value_key(char)}
    ]
    assert recased_apart == []
    plain_casefold_apart = [
        f"U+{point:04X}"
        for point in range(sys.maxunicode + 1)
        if chr(point).upper().casefold() != chr(point).casefold()
    ]
    assert plain_casefold_apart == ["U+0131"]  # the one character the key folds beyond ``str.casefold``


def test_hash_gives_a_value_and_its_upper_case_one_token() -> None:
    hashed = Hash(key="pinned-key")
    assert hashed.replace(text="Işık", label="first_name") == hashed.replace(text="IŞIK", label="first_name")
    assert hashed.replace(text="IŞIK", label="first_name") == "<HASH_FIRST_NAME_d0f42e55c22c>"


def test_caseless_matching_keeps_the_dotless_i_apart_where_value_key_does_not() -> None:
    """The second place the two differ: the search keeps "ı" apart from "i", so "kıl" is not a literal of "kil"."""
    from anonymizer.engine.value_matching import MatchMode, matcher

    rule = matcher(MatchMode.CASELESS)
    assert value_key("kıl") == value_key("kil")
    assert not rule.match(["kıl"], "kil", "")[rule.key("kıl")].source
    assert rule.match(["kıl"], "KIL kıl", "")[rule.key("kıl")].source


def test_caseless_matching_keeps_short_codes_cased_where_value_key_does_not() -> None:
    """One place the two differ: ``is_short_code`` values ("ID") keep their case in the search, as in
    ``FOLDED``, so "ID" is not a literal of "an id"; ``value_key`` folds them like any value."""
    from anonymizer.engine.value_matching import MatchMode, matcher

    rule = matcher(MatchMode.CASELESS)
    assert value_key("ID") == value_key("id")
    assert not rule.match(["ID"], "show an id", "")[rule.key("ID")].source
    assert rule.match(["ID"], "show an ID", "")[rule.key("ID")].source
