# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``FOLDED`` drops the accents of Latin, Greek and Cyrillic letters, the vowel points of Arabic and Hebrew and the
Indic nukta, and keeps the marks that spell other scripts: vowel signs, viramas, tone marks and voicing marks."""

from __future__ import annotations

import random
import sys
import unicodedata

import pytest
import regex

from anonymizer.engine import value_matching
from anonymizer.engine.spans import Span
from anonymizer.engine.value_matching import MatchMode, count_values

_FOLDED = value_matching.matcher(MatchMode.FOLDED)

# Python's ``unicodedata`` and ``regex`` may carry different Unicode versions; iterate only marks both assign.
_MN = regex.compile(r"\p{Mn}")
_MARKS = [
    chr(cp)
    for cp in range(sys.maxunicode + 1)
    if unicodedata.category(chr(cp)) == "Mn" and _MN.match(chr(cp)) is not None
]
_STRIP_BASES = {"Latin": "e", "Greek": "\u03b1", "Cyrillic": "\u0438", "Arabic": "\u0628", "Hebrew": "\u05d1"}
_STRIP_SCRIPTS = regex.compile(
    r"[\p{sc=Latin}\p{sc=Greek}\p{sc=Cyrillic}\p{sc=Arabic}\p{sc=Hebrew}\p{sc=Common}\p{sc=Inherited}\p{sc=Unknown}]"
)
_IGNORABLE = regex.compile(r"\p{Default_Ignorable_Code_Point}")  # dropped before marks are judged
_NUKTA_SCRIPTS = regex.compile(
    r"[\p{sc=Devanagari}\p{sc=Bengali}\p{sc=Gurmukhi}\p{sc=Gujarati}\p{sc=Oriya}\p{sc=Tamil}\p{sc=Telugu}"
    r"\p{sc=Kannada}\p{sc=Malayalam}]"
)


def _found(value: str, text: str) -> int:
    """How often ``FOLDED`` finds ``value`` in ``text``."""
    return sum(x.in_source for x in count_values(text, [], "", [value], mode=MatchMode.FOLDED))


@pytest.mark.parametrize("script", sorted(_STRIP_BASES))
def test_marks_on_strip_scripts_fold_away(script: str) -> None:
    """Every nonspacing mark after a Latin, Greek, Cyrillic, Arabic or Hebrew letter is dropped, so the letter alone
    has the same key and occurs in the marked letter."""
    base = _STRIP_BASES[script]
    for mark in _MARKS:
        assert _FOLDED.key(base + mark) == _FOLDED.key(base), f"U+{ord(mark):04X}"
        assert _found(base, base + mark) == 1, f"U+{ord(mark):04X}"


def _base_before(mark: str) -> str | None:
    """The nearest letter (``Lo``) before ``mark`` in code point order: its usual base."""
    for cp in range(ord(mark) - 1, max(ord(mark) - 0x100, -1), -1):
        if unicodedata.category(chr(cp)) == "Lo" and regex.match(r"\p{Lo}", chr(cp)):
            return chr(cp)
    return None


def _kept_cases() -> list[tuple[str, str]]:
    cases = []
    for mark in _MARKS:
        if _STRIP_SCRIPTS.match(mark) or _IGNORABLE.match(mark):
            continue
        base = _base_before(mark)
        if base is None or _STRIP_SCRIPTS.match(base):
            continue
        if unicodedata.combining(mark) == 7 and _NUKTA_SCRIPTS.match(base):
            continue
        cases.append((base, mark))
    return cases


def test_marks_on_other_scripts_are_kept() -> None:
    """Every nonspacing mark of another script, after a letter of its block, is part of the spelling: the letter alone
    has another key and does not occur in the marked letter."""
    cases = _kept_cases()
    assert len(cases) > 500
    for base, mark in cases:
        assert _FOLDED.key(base + mark) != _FOLDED.key(base), f"U+{ord(base):04X} U+{ord(mark):04X}"
        assert _found(base, base + mark + " ") == 0, f"U+{ord(base):04X} U+{ord(mark):04X}"


@pytest.mark.parametrize(
    ("base", "mark"),
    [
        pytest.param("\u30ab", "\u3099", id="katakana-voicing"),
        pytest.param("\u304b", "\u3099", id="hiragana-voicing"),
        pytest.param("\u0915", "\u0300", id="devanagari-grave"),
        pytest.param("\u0915", "\u0951", id="devanagari-stress"),
    ],
)
def test_inherited_marks_follow_their_base(base: str, mark: str) -> None:
    """A mark of the Inherited script is kept after a kana or Devanagari letter: the rule reads the base."""
    assert _FOLDED.key(base + mark) != _FOLDED.key(base)


def test_the_base_decides_not_the_mark() -> None:
    """U+0301 is dropped after "e" and kept after क."""
    assert _FOLDED.key("e\u0301") == _FOLDED.key("e")
    assert _FOLDED.key("\u0915\u0301") != _FOLDED.key("\u0915")
    assert _found("\u0915", "\u0915\u0301 ") == 0


def test_a_joiner_leaves_the_base_before_it() -> None:
    """In the Bengali ya-phala after ra (র ZWJ ্ য) the virama's base is র, not the joiner, so it is kept."""
    ya_phala = "\u09b0\u200d\u09cd\u09af"
    assert _FOLDED.key(ya_phala) != _FOLDED.key("\u09b0\u200d\u09af")
    assert _found(ya_phala, "\u09b0\u200d\u09af ") == 0


@pytest.mark.parametrize(
    ("consonant", "nukta"),
    [
        pytest.param("\u091c", "\u093c", id="devanagari"),
        pytest.param("\u09a1", "\u09bc", id="bengali"),
        pytest.param("\u0a1c", "\u0a3c", id="gurmukhi"),
        pytest.param("\u0a9c", "\u0abc", id="gujarati"),
        pytest.param("\u0b21", "\u0b3c", id="oriya"),
        pytest.param("\u0c1c", "\u0c3c", id="telugu"),
        pytest.param("\u0c9c", "\u0cbc", id="kannada"),
    ],
)
def test_the_nukta_folds_as_an_accent(consonant: str, nukta: str) -> None:
    """A nukta after an Indic consonant is dropped, as an accent is: ज़ and ज share a key and occur in each other."""
    assert _FOLDED.key(consonant + nukta) == _FOLDED.key(consonant)
    assert _found(consonant, consonant + nukta + " ") == 1
    assert _found(consonant + nukta, consonant + " ") == 1


def test_every_nukta_script_with_a_nukta_has_a_case() -> None:
    """The nukta cases above cover every ccc-7 mark of the nukta scripts in this Python's Unicode data (Tamil and
    Malayalam have none)."""
    nuktas = {
        mark
        for mark in _MARKS
        if unicodedata.combining(mark) == 7 and _NUKTA_SCRIPTS.match(mark) and unicodedata.name(mark).endswith("NUKTA")
    }
    assert nuktas == {"\u093c", "\u09bc", "\u0a3c", "\u0abc", "\u0b3c", "\u0c3c", "\u0cbc"}


_POOL = [
    *(chr(cp) for cp in range(0x0915, 0x0940)),
    *(chr(cp) for cp in range(0x0941, 0x094E)),
    "\u0958",
    *(chr(cp) for cp in range(0x0E01, 0x0E3B)),
    *(chr(cp) for cp in range(0x0E40, 0x0E4F)),
    *(chr(cp) for cp in range(0x3041, 0x3097)),
    *(chr(cp) for cp in range(0x30A1, 0x30FB)),
    "\u3099",
    "\u309a",
    "\u0b95",
    "\u0bcd",
    "\u0bbf",
    "e",
    "\u0301",
    " ",
    "\u200d",
    "\u00ad",
]


def test_text_and_aligned_agree_on_marked_scripts() -> None:
    """Each ``FOLDED`` step gives the same text through ``text`` and through ``aligned``, on random Devanagari, Thai,
    kana and Tamil strings mixed with accents, joiners and soft hyphens."""
    rng = random.Random(1210)
    pipeline = value_matching._PIPELINES[MatchMode.FOLDED]
    for _ in range(5_000):
        text = "".join(rng.choice(_POOL) for _ in range(rng.randint(0, 12)))
        chars: value_matching._Chars = [(c, i, i) for i, c in enumerate(text)]
        out = text
        for step in pipeline.normalizers:
            out = step.text(out)
            chars = step.aligned(chars)
            assert out == "".join(c for c, *_ in chars), (repr(text), type(step).__name__)


# Different words that differ by a kept mark, and controls whose result does not change.
_DIFFERENT_WORDS = [
    pytest.param("\u092e\u0930\u093e", "\u092e\u0947\u0930\u093e \u0918\u0930", id="devanagari-vowel-sign"),
    pytest.param("\u0930\u093e\u092e", "\u0930\u093e\u092e\u0942", id="devanagari-suffix"),
    pytest.param("\u0915\u0924", "\u0915\u094d\u0924", id="devanagari-virama"),
    pytest.param("\u0e21\u0e32\u0e19\u0e35", "\u0e17\u0e23\u0e21\u0e32\u0e19", id="thai-substring"),
    pytest.param("\u0e44\u0e21\u0e49", "\u0e44\u0e21\u0e48\u0e44\u0e1b", id="thai-tone-mark"),
    pytest.param("\u0e19\u0e49\u0e33", "\u0e19\u0e32\u0e14\u0e35", id="thai-sara-am"),
    pytest.param("\u30ac\u30b9", "\u30ab\u30b9\u30c6\u30e9", id="kana-voicing"),
    pytest.param("\u0b95\u0ba4", "\u0b95\u0bcd\u0ba4", id="tamil-pulli"),
    pytest.param("\u0995\u09b2", "\u0995\u09c1\u09b2", id="bengali-vowel-sign"),
]
_SAME_VALUE = [
    pytest.param("Jos\u00e9", "Jose", id="latin"),
    pytest.param("H\u00e0n", "h\u1ea1n", id="vietnamese"),
    pytest.param("\u0386\u03bd\u03bd\u03b1", "\u0391\u03bd\u03bd\u03b1", id="greek"),
    pytest.param("\u0451\u0436", "\u0435\u0436", id="cyrillic"),
    pytest.param("\u0645\u062d\u0645\u062f", "\u0645\u064f\u062d\u064e\u0645\u064e\u0651\u062f", id="arabic-harakat"),
    pytest.param("\u05d3\u05d5\u05d3", "\u05d3\u05b8\u05bc\u05d5\u05b4\u05d3", id="hebrew-niqqud"),
    pytest.param("\u091c\u093c\u0930\u093e", "\u091c\u0930\u093e", id="devanagari-nukta"),
]
_NEVER = [
    pytest.param("Ana", "Anna", id="latin"),
    pytest.param("\u092e\u093e\u0928\u0940", "\u092e\u0928\u0940", id="devanagari-spacing-mark"),
]


def _checks(value: str, text: str) -> tuple[bool, bool]:
    """Whether Rewrite's ``replacements_applied`` fails with ``value`` replaced by ``text``, and whether Replace's
    ``undetected_value_kept`` flags ``text`` when the source holds ``value`` twice, once detected."""
    detected = [(Span(0, len(value)), "name")]
    rewrite = count_values(value, detected, text, mode=MatchMode.FOLDED)
    replace = count_values(f"{value} said {value}", detected, text, mode=MatchMode.FOLDED)
    return any(x.over_bound for x in rewrite), any(x.undetected_kept for x in replace)


@pytest.mark.parametrize(("value", "text"), _DIFFERENT_WORDS)
def test_a_different_word_is_not_the_value(value: str, text: str) -> None:
    """A text holding only a word that differs from the value by a kept mark passes and is not flagged."""
    assert _checks(value, text) == (False, False)


@pytest.mark.parametrize(("value", "text"), _SAME_VALUE)
def test_an_accent_variant_is_still_the_value(value: str, text: str) -> None:
    """A text holding the value with its accents, vowel points or nukta added or dropped still fails and is flagged."""
    assert _checks(value, text) == (True, True)


@pytest.mark.parametrize(("value", "text"), _NEVER)
def test_an_unrelated_word_was_never_the_value(value: str, text: str) -> None:
    assert _checks(value, text) == (False, False)
