# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``exact_spans`` is ``matcher(MatchMode.EXACT).match`` found in one automaton pass: the same keys and the same
source spans, on random texts and on the Unicode edge cases of the EXACT rule."""

from __future__ import annotations

import random

import pytest

from anonymizer.engine.spans import Span, Spans
from anonymizer.engine.value_matching import MatchKey, MatchMode, exact_spans, matcher


def _reference(text: str, values: list[str]) -> dict[MatchKey, Spans]:
    return {key: found.source for key, found in matcher(MatchMode.EXACT).match(values, text, "").items()}


_CASES = [
    ("Lê Lê Le", ["Le", "Lê", "Lê"]),  # NFC and NFD; "Le" does not end before a mark
    ("บ้าน บาน", ["บาน", "บ้าน"]),  # Thai
    ("ज़रा जरा", ["जरा", "ज़रा"]),  # nukta
    ("Alice‍\U0001f469 \U0001f469‍\U0001f469 Alice️b", ["Alice", "\U0001f469"]),  # ZWJ, selectors
    ("北京大学在北京", ["北京", "北"]),  # unspaced: 2 chars, 1 char
    ("Ann Ann Ann", [" Ann ", "Ann", "Ann Ann", "", "  "]),  # stripped keys, blank keys
    ("Mary Jane, Mary\nJane", ["Mary Jane"]),
    ("ID id Id", ["ID", "id"]),
]


@pytest.mark.parametrize(("text", "values"), _CASES)
def test_the_unicode_cases_match_the_exact_matcher(text: str, values: list[str]) -> None:
    assert exact_spans(text, values) == _reference(text, values)


def test_a_one_character_unspaced_key_gets_no_match() -> None:
    assert exact_spans("北京", ["北"]) == {}


def test_overlapping_matches_are_all_found() -> None:
    assert exact_spans("Ann Ann Ann", ["Ann Ann"]) == {MatchKey("Ann Ann"): Spans([Span(0, 7), Span(4, 11)])}


_ALPHABET = ["Ann", "Bo", "ann", " ", "  ", "\n", "-", "é", "é", "北", "京", "‍", "1"]


@pytest.mark.parametrize("seed", range(300))
def test_random_texts_match_the_exact_matcher(seed: int) -> None:
    rng = random.Random(seed)
    text = "".join(rng.choice(_ALPHABET) for _ in range(rng.randint(0, 40)))
    values = ["".join(rng.choice(_ALPHABET) for _ in range(rng.randint(1, 3))) for _ in range(rng.randint(1, 8))]
    values += [text[i:j] for i, j in (sorted(rng.sample(range(len(text) + 1), 2)) for _ in range(3))] if text else []
    assert exact_spans(text, values) == _reference(text, values)
