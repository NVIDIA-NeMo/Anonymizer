# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The automaton finds what one ``occurrences`` search per needle finds."""

from __future__ import annotations

import random

import pytest

from anonymizer.engine.aho_corasick import Automaton
from anonymizer.engine.value_matching import occurrences


def _brute(text: str, needles: list[str]) -> list[tuple[int, int]]:
    return sorted((start, i) for i, needle in enumerate(needles) if needle for start in occurrences(text, needle))


def test_shared_prefixes_nested_needles_and_overlaps() -> None:
    needles = ["he", "she", "his", "hers", "h", "e", "ers"]
    text = "ushers shehis hershe"
    assert sorted(Automaton(needles).starts(text)) == _brute(text, needles)


def test_overlapping_occurrences_of_one_needle() -> None:
    assert sorted(Automaton(["aa"]).starts("aaaa")) == [(0, 0), (1, 0), (2, 0)]


def test_a_repeated_needle_is_reported_under_each_index_and_an_empty_one_never() -> None:
    assert sorted(Automaton(["ab", "", "ab"]).starts("xab")) == [(1, 0), (1, 2)]


def test_occurrences_ending_together_come_longest_first() -> None:
    assert list(Automaton(["c", "abc", "bc"]).starts("abc")) == [(0, 1), (1, 2), (2, 0)]


def test_non_bmp_and_combining_characters_are_code_points() -> None:
    needles = ["\U0001f469", "é", "\U00020000\U00020001", "Le"]
    text = "Lê Lê \U00020000\U00020001\U00020000 é\U0001f469‍\U0001f469"
    assert sorted(Automaton(needles).starts(text)) == _brute(text, needles)


@pytest.mark.parametrize("seed", range(200))
def test_random_needle_sets_agree_with_brute_force(seed: int) -> None:
    rng = random.Random(seed)
    alphabet = rng.choice(["ab", "abc", "ab́\U0001f600 "])
    text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 80)))
    needles = ["".join(rng.choice(alphabet) for _ in range(rng.randint(0, 5))) for _ in range(rng.randint(1, 12))]
    assert sorted(Automaton(needles).starts(text)) == _brute(text, needles)
