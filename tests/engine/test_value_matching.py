# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``count_values`` matches as the per-call rule does, and the Replace check compiles no pattern per value."""

from __future__ import annotations

import random
import unicodedata
from collections.abc import Callable, Iterable
from enum import StrEnum
from types import SimpleNamespace
from typing import Any

import pytest
import regex

from anonymizer.engine import value_matching
from anonymizer.engine.graph_core.authoring import Assessor, GraphScope, Mention
from anonymizer.engine.replace.route import _verify_no_original
from anonymizer.engine.schemas import EntitySchema
from anonymizer.engine.spans import Span, Spans
from anonymizer.engine.value_matching import (
    FoldedValues,
    Leftover,
    Matcher,
    MatchMode,
    count_values,
    entity_spans,
    format_cause,
    word_runs,
)
from anonymizer.engine.value_matching import (
    normalized as _normalized,
)

# Each matcher backend, and the categories of disagreement with the reference rule ``_occurs`` it may show on the
# shared corpus (``_category``). A new backend adds a column here and runs every ``matcher`` test.
_BACKENDS: dict[str, Callable[[MatchMode], Matcher]] = {"pipeline": value_matching.matcher}


class _Disagreement(StrEnum):
    """Why a backend may disagree with ``_occurs`` on a text (``_category``)."""

    SOURCE_DECIDES = "source_decides"
    UNEXPLAINED = "unexplained"


_ALLOWED: dict[str, frozenset[_Disagreement]] = {"pipeline": frozenset()}


@pytest.fixture(params=sorted(_BACKENDS))
def matcher(request: pytest.FixtureRequest) -> tuple[str, Callable[[MatchMode], Matcher]]:
    return request.param, _BACKENDS[request.param]


def _occurs(value: str, text: str, folded: str) -> bool:
    """Whether ``value`` occurs in ``text`` (both ``normalized``; ``folded`` is ``text`` casefolded): the reference
    rule, written as one search rather than as the pipeline.

    Case-insensitive unless ``is_short_code``. No match starts on a ``_GLUE_CLASS`` character that does not follow a
    control, or ends before one, except a ``_JOINERS`` character that does not follow a ``_JOIN_HOST`` character. A
    value whose first and last characters are in ``_UNSPACED`` matches as a substring when it has two or more
    characters, and never when it has one; any other value matches where no letter, mark or number directly precedes
    or follows it.
    """
    vm = value_matching
    if not value:
        return False
    if not vm.is_short_code(value):
        value, text = value.casefold(), folded
    glued = {
        m.start()
        for m in regex.finditer(vm._GLUE_CLASS, text)
        if not (m.start() > 0 and vm._CONTROL.match(text, m.start() - 1))
    }
    loose = {k for k in glued if text[k] in vm._JOINERS and (k == 0 or vm._JOIN_HOST.match(text, k - 1) is None)}
    if vm._unspaced(value[0]) and vm._unspaced(value[-1]):
        if len(value) < 2:
            return False
        pattern = regex.compile(regex.escape(value))
    else:
        pattern = regex.compile(f"(?<!{vm._WORD})" + regex.escape(value) + f"(?!{vm._JOINED_WORD})")
    return any(
        m.start() not in glued and (m.end() not in glued or m.end() in loose)
        for m in pattern.finditer(text, overlapped=True)
    )


def _mapped(text: str) -> tuple[tuple[str, list[int]], tuple[str, list[int]]]:
    """The ``FOLDED`` cased and casefolded views of ``text``, each with the source index of every character."""
    cased, folded = value_matching._PIPELINES[MatchMode.FOLDED].views(text)
    return (cased.text, list(cased.origin)), (folded.text, list(folded.origin))


def _source_decides(text: str) -> bool:
    """Whether ``FOLDED`` matching in ``text`` reads the source, which the folded-text reference ``_occurs`` cannot: a
    dropped zero-width space or word joiner (still a word edge), or a joiner or variation selector after a different
    kind of character in the source than in the folded text (a stripped virama, a decomposed symbol)."""
    if any(c in value_matching._BREAKS for c in text):
        return True
    for j, c in enumerate(text):
        if j and c in value_matching._JOINERS:
            folded = _normalized(text[:j])
            host = value_matching._JOIN_HOST
            if bool(host.match(text, j - 1)) != bool(folded and host.match(folded, len(folded) - 1)):
                return True
    return False


def _reference_any_value_occurs(values: Iterable[str], text: str) -> bool:
    """The matching rule applied per call: every value normalized and matched on its own."""
    plain = _normalized(text)
    folded = plain.casefold()
    return any(_occurs(_normalized(value), plain, folded) for value in values)


def _counts(
    source: str, spans: list[tuple[int, int]], output: str, values: list[str] | None = None
) -> tuple[Leftover, ...]:
    """``count_values`` over ``spans`` in position order, each labelled ``name``; an empty or out-of-range span is
    unusable but keeps its position."""
    ordered = sorted(spans, key=lambda span: span[0])
    usable = [Span(a, b) if 0 <= a < b <= len(source) else None for a, b in ordered]
    return count_values(source, [(span, "name") for span in usable], output, values, mode=MatchMode.FOLDED)


def _nums(leftovers: tuple[Leftover, ...]) -> list[tuple[int | None, int, int, int]]:
    return [(x.position, x.in_source, x.detected, x.in_output) for x in leftovers]


# Case, short codes, CJK, Thai, accents (precomposed and combining), casefold expansion, fullwidth, digits,
# punctuation and word boundaries; and marks that NFKD keeps (not Mn) but reorders by combining class: musical
# symbols, a precomposed note that decomposes into them, a Hangul tone mark, viramas and a Vietnamese reading mark;
# and Mn marks of class 0 (dropped, so they can leave the marks around them out of canonical order).
_ALPHABET = ["a", "b", "c", "A", "B", "C", " ", "  ", "中", "文", "ก", "é", "e\u0301", "É", "ß", "Ａ", "1", "'",
             "-", "_", ".", ",", "\n", "\U0001d165", "\U0001d16d", "\U0001d16e", "\U0001d160", "\u302e",
             "\u1715", "\ua953", "\U00016ff0", "\u093a", "\ufe0f"]  # fmt: skip


def _string(rng: random.Random, low: int, high: int) -> str:
    return "".join(rng.choice(_ALPHABET) for _ in range(rng.randint(low, high)))


def _corpus(size: int, seed: int = 20261117) -> list[tuple[list[str], str]]:
    rng = random.Random(seed)
    pairs = []
    for _ in range(size):
        text = _string(rng, 0, 14)
        values = [_string(rng, 0, 4) for _ in range(rng.randint(0, 3))]
        if text and rng.random() < 0.5:  # a slice of the text, so that matches are common
            start = rng.randrange(len(text))
            values.append(text[start : start + rng.randint(1, 4)])
        pairs.append((values, text))
    return pairs


@pytest.mark.parametrize(
    ("values", "text", "expected"),
    [
        (["ID"], "my id is", False),  # a short code keeps its case
        (["ID"], "my ID is", True),
        (["alice"], "ALICE wrote", True),
        (["Ali"], "Alice", False),  # no match inside a word
        (["José"], "Jose\u0301 left", True),  # combining accent
        (["中文"], "这是中文书", True),  # unspaced script: substring
        (["中"], "中文", False),  # one unspaced character never matches
        (["a_b"], "xa_b", False),  # underscore is not a boundary
        (["", "  "], "anything", False),
    ],
)
def test_count_values_examples(values: list[str], text: str, expected: bool) -> None:
    """The text is counted the same way as the source and as the output."""
    assert any(c.in_source for c in _counts(text, [], "", values)) is expected
    assert any(c.in_output for c in _counts("", [], text, values)) is expected
    assert _reference_any_value_occurs(values, text) is expected


def test_mapped_normalization_equals_normalized_on_the_corpus() -> None:
    for _, text in _corpus(20_000):
        (plain, origin), (folded, folded_origin) = _mapped(text)
        assert plain == _normalized(text)
        assert folded == plain.casefold()
        assert len(origin) == len(plain) and len(folded_origin) == len(folded)


def _category(text: str) -> _Disagreement:
    """Why a backend may disagree with ``_occurs`` on ``text``: the source decides, or nothing explains it."""
    return _Disagreement.SOURCE_DECIDES if _source_decides(text) else _Disagreement.UNEXPLAINED


def test_each_backend_finds_a_value_exactly_when_the_reference_rule_does(
    matcher: tuple[str, Callable[[MatchMode], Matcher]],
) -> None:
    """The differential test: every disagreement with the reference on the shared corpus is in an allowed category."""
    name, backend = matcher
    folded = backend(MatchMode.FOLDED)
    corpus = _corpus(20_000)
    mismatches = [
        (_category(t), v, t)
        for v, t in corpus
        if any(f.output for f in folded.match(v, "", t).values()) != _reference_any_value_occurs(v, t)
    ]
    assert [m for m in mismatches if m[0] not in _ALLOWED[name]] == []
    assert (
        sum(_reference_any_value_occurs(v, t) for v, t in corpus) > 1_500
    )  # matches, not only misses (marks of every kind now end more words)


def test_the_matcher_contract(matcher: tuple[str, Callable[[MatchMode], Matcher]]) -> None:
    """Spans of the original text, overlaps included; the key is the identity, under the first given form; values
    are searched as given; a one-character unspaced key is not judged."""
    _, backend = matcher
    folded, exact = backend(MatchMode.FOLDED), backend(MatchMode.EXACT)
    found = folded.match(["Jose\u0301", "José"], "", "Ｊosé jOSÉ")
    assert [(f.value, [(s.start, s.end) for s in f.output]) for f in found.values()] == [
        ("Jose\u0301", [(0, 4), (5, 9)])
    ]
    assert [(s.start, s.end) for s in exact.match(["aa"], "", "aa aa")[exact.key("aa")].output] == [(0, 2), (3, 5)]
    assert [(s.start, s.end) for s in exact.match(["中中"], "", "中中中")[exact.key("中中")].output] == [(0, 2), (1, 3)]
    assert exact.match([" Alice "], "Alice", "")[exact.key("Alice")].value == " Alice "
    assert not folded.judges("王") and not folded.judges(" ") and folded.judges("王明")
    assert folded.match(["王", ""], "王", "王") == {}


def test_case_variants_are_three_folded_values_with_one_count() -> None:
    """Today's grouping (``keep``): the ``FOLDED`` key keeps case, so each spelling is its own Leftover."""
    source = "Alice met ALICE and alice."
    leftovers = count_values(source, [], source, ["Alice", "alice", "ALICE"], mode=MatchMode.FOLDED)
    assert [(x.value, x.in_source, x.in_output) for x in leftovers] == [
        ("ALICE", 3, 3),
        ("Alice", 3, 3),
        ("alice", 3, 3),
    ]


def test_documented_leftover_key_examples() -> None:
    """The examples the ``Leftover.key`` docs give (docstring, docs/concepts, CHANGELOG): under ``FOLDED`` "José" and
    "Jose", and " Alice " and "Alice", share a key and count as one Leftover; "Alice" and "alice" do not."""
    rule = value_matching.matcher(MatchMode.FOLDED)
    assert rule.key("José") == rule.key("Jose")
    assert rule.key(" Alice ") == rule.key("Alice")
    assert rule.key("Alice") != rule.key("alice")
    source = "José met Jose; Alice met alice."
    leftovers = count_values(source, [], source, ["José", "Jose", " Alice ", "Alice", "alice"], mode=MatchMode.FOLDED)
    assert sorted(x.value for x in leftovers) == [" Alice ", "José", "alice"]


def test_every_reported_span_is_a_span_of_the_text_holding_the_value() -> None:
    """Spans stay valid where canonical reordering moves a mark ahead of the character it followed."""
    checked = 0
    for values, text in _corpus(20_000):
        for leftover in _counts("", [], text, values):
            key = _normalized(leftover.value).casefold()
            for span in leftover.output_spans:
                assert 0 <= span.start < span.end <= len(text)
                assert key in _normalized(text[span.slice]).casefold()
                checked += 1
    assert checked > 2_000


_MIRA = "Mira\U0001d157\U0001d16d\U0001d16e"  # the last two marks are out of canonical order


@pytest.mark.parametrize(
    ("value", "output"),
    [
        (_MIRA, f"{_MIRA} called."),  # copied verbatim
        (_MIRA, "Mira\U0001d157\U0001d16e\U0001d16d called."),  # copied in canonical order
        ("김\u302e\u1715", "김\u302e\u1715 called."),  # Hangul tone mark then virama
        ("Ana\ua953\U00016ff0", "Ana\ua953\U00016ff0 called."),  # virama then Vietnamese reading mark
        ("Mira\U0001d16d\u093a\u1b44", "Mira\U0001d16d\u093a\u1b44 called."),  # normalizing twice reorders
        ("Ana\u302e\ufe0f\u1715", "Ana\u302e\ufe0f\u1715 called."),
    ],
)
def test_a_value_with_reordered_marks_is_found_where_it_occurs(value: str, output: str) -> None:
    source = f"{value} called."
    leftovers = count_values(source, [(Span(0, len(value)), "first_name")], output, mode=MatchMode.FOLDED)
    assert format_cause(leftovers) == "e0:N1,D1,O1"
    assert leftovers[0].output_spans == Spans([Span(0, len(output) - len(" called."))])


def test_a_value_inside_another_detected_value() -> None:
    source = "May Smith met May."
    spans = [(14, 17), (0, 9)]  # unsorted on purpose: positions follow the start
    kept = _counts(source, spans, "[R] met May.")
    assert _nums(kept) == [(0, 1, 1, 0), (1, 2, 2, 1)]  # "May Smith" at 0, "May" at its own span 1
    assert [c.over_bound for c in kept] == [False, True]
    assert not any(c.over_bound for c in _counts(source, spans, "[R] met [R]."))


def test_a_value_takes_its_own_span_position() -> None:
    """A match of John inside "John Smith" comes first, but John's position is its own span."""
    source = "John Smith called. John said hi."
    counts = _counts(source, [(0, 10), (19, 23)], "[A] called. John said hi.")
    assert _nums(counts) == [(0, 1, 1, 0), (1, 2, 2, 1)]
    assert format_cause(c for c in counts if c.over_bound) == "e1:N2,D2,O1"


def test_a_value_whose_span_cuts_a_word_keeps_its_position() -> None:
    """The value "field" inside "Mayfield" never matches as a word, yet it keeps its span's position."""
    field, may = _counts("Mayfield and May.", [(3, 8), (13, 16)], "MayXYZ and Ann.")
    assert (field.position, field.in_source) == (0, 0)
    assert (may.position, may.in_source, may.detected) == (1, 1, 1)


def test_straddling_and_overlapping_matches() -> None:
    (straddle,) = _counts("ha ha ha", [(3, 8)], "ha [R]", ["ha ha"])
    assert (straddle.in_source, straddle.detected, straddle.in_output) == (2, 1, 0)  # "ha ha" at 0 straddles the span
    (count,) = _counts("Al Al", [(0, 2), (3, 5)], "Al", ["Al"])
    assert (count.position, count.in_source, count.detected, count.in_output) == (0, 2, 2, 1)


def test_a_match_inside_an_outer_span_with_a_nested_one_is_detected() -> None:
    """Overlapping spans: a match inside the outer span counts as detected, though a later span starts before it."""
    source, spans = "John Q. Smith met Ann.", [(0, 13), (5, 7)]
    smith, john = (_counts(source, spans, "Smith met [A].", [value])[0] for value in ("Smith", "John Q. Smith"))
    assert (smith.position, smith.in_source, smith.detected, smith.in_output, smith.over_bound) == (0, 1, 1, 1, True)
    assert (john.position, john.in_source, john.detected) == (0, 1, 1)


def test_a_match_held_by_overlapping_spans_takes_the_one_reaching_furthest() -> None:
    (count,) = _counts("aaa bbb ccc ddd eee fff ggg hhh", [(0, 12), (3, 30)], "", ["bbb"])
    assert (count.position, count.in_source, count.detected) == (1, 1, 1)


def test_unusable_spans_still_count_toward_positions() -> None:
    (count,) = _counts("Call Alice.", [(5, 10), (0, 0)], "Call Alice.")  # (0, 0) is empty: index 0, unused
    assert _nums((count,)) == [(1, 1, 1, 1)]


def test_the_cause_holds_positions_and_counts_never_value_text() -> None:
    canary = "Zyxwvutsrq"
    source = f"{canary} met {canary}. Bob left."
    spans = [(0, len(canary)), (source.index("Bob"), source.index("Bob") + 3)]
    counts = _counts(source, spans, f"{canary}, {canary} and Bob.")
    cause = format_cause(c for c in counts if c.over_bound)
    assert cause == "e0:N2,D1,O2;e1:N1,D1,O1"
    assert canary.casefold() not in cause.casefold()


def test_equal_counts_give_one_entry_each() -> None:
    source = "Alice met Bob."
    counts = _counts(source, [(0, 5), (10, 13)], source)
    assert format_cause(c for c in counts if c.over_bound) == "e0:N1,D1,O1;e1:N1,D1,O1"


def test_a_value_no_span_holds_has_no_position() -> None:
    assert format_cause(_counts("Alice met Bob.", [], "Bob", ["Bob"])) == "e-:N1,D0,O1"


def test_count_values_reports_where_the_value_occurs() -> None:
    source = "Call Alice. ALICE will answer."
    (count,) = _counts(source, [(5, 10)], "Alice and alice.")
    assert (count.value, count.label, count.span) == ("Alice", "name", Span(5, 10))
    assert count.undetected_spans == Spans([Span(12, 17)])
    assert count.output_spans == Spans([Span(0, 5), Span(10, 15)])
    assert (count.in_source, count.detected, count.in_output, count.over_bound, count.undetected_kept) == (
        2,
        1,
        2,
        True,
        True,
    )


@pytest.mark.parametrize(
    ("output", "over_bound", "undetected_kept"),
    [("Sara and Sara.", False, False), ("Alice and Sara.", False, True), ("Alice and Alice.", True, True)],
)
def test_the_bound_and_the_kept_undetected_value(output: str, over_bound: bool, undetected_kept: bool) -> None:
    """Alice is detected once and missed once: the output may hold her once, and holding her at all keeps the miss."""
    (count,) = _counts("Call Alice. Alice will answer.", [(5, 10)], output)
    assert (count.over_bound, count.undetected_kept) == (over_bound, undetected_kept)


@pytest.mark.parametrize("n", [5, 60])
def test_no_original_check_compiles_no_pattern_per_value(monkeypatch: pytest.MonkeyPatch, n: int) -> None:
    """``n`` distinct names, each replaced: the check compiles no pattern for any name (word edges are checked in
    place), so its cost does not grow with a regex compile per value."""
    calls = {"escape": 0, "compile": 0}

    def counted(name: str) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            calls[name] += 1
            return getattr(regex, name)(*args, **kwargs)

        return call

    shim = SimpleNamespace(**{k: getattr(regex, k) for k in dir(regex) if not k.startswith("__")})
    shim.escape, shim.compile = counted("escape"), counted("compile")
    monkeypatch.setattr(value_matching, "regex", shim)

    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]
    names = [(words[i % 8] + words[i // 8 % 8] + words[i // 64 % 8]).capitalize() for i in range(n)]
    source, spans = "", []
    for name in names:
        start = len(source) + len("Customer ")
        source += f"Customer {name} called today. "
        spans.append((start, start + len(name)))
    scope = GraphScope()
    target = scope.datum(source)
    mentions = tuple(Mention(target, Span(a, b), "first_name") for a, b in spans)
    text = source
    for j, (a, b) in reversed(list(enumerate(spans))):
        text = text[:a] + f"P{j}" + text[b:]

    assessment = _verify_no_original(text, source, mentions, {}, Assessor(target))

    assert (assessment.satisfied, assessment.reason) == (True, "")
    assert calls == {"escape": 0, "compile": 0}


@pytest.mark.parametrize(
    ("source", "span", "values"),
    [("John Smith called.", (0, 10), ["John", "Smith"]), ("田中太郎さん", (0, 4), ["田中", "太郎"])],
)
def test_values_named_by_a_containing_span_keep_their_own_value(
    source: str, span: tuple[int, int], values: list[str]
) -> None:
    """Values without a span of their own are named by the span holding them, yet each record keeps its value."""
    leftovers = _counts(source, [span], "", values)
    assert [(x.position, x.value, x.span) for x in leftovers] == [(0, value, Span(*span)) for value in sorted(values)]
    assert [source[x.span.slice] for x in leftovers if x.span] == [source[span[0] : span[1]]] * len(values)


def test_a_value_keeps_the_form_it_was_given() -> None:
    (count,) = _counts("José met Jose.", [(0, 4)], "", ["José", "Jose"])
    assert (count.value, count.in_source) == ("José", 2)


def test_entity_spans_keep_every_position_and_only_usable_spans() -> None:
    source = "Ann met Bob."
    raw = [("Bob", 8, 11), ("Ann", 0, 3), ("Bo", 8, 11), ("x", 4, 99), ("", 5, 5), ("Ann", -3, 0)]
    entities = [
        EntitySchema(value=v, label=f"l{i}", start_position=a, end_position=b) for i, (v, a, b) in enumerate(raw)
    ]
    assert entity_spans(source, entities) == [
        (None, "l5"),  # negative start
        (Span(0, 3), "l1"),
        (None, "l3"),  # out of range
        (None, "l4"),  # empty
        (Span(8, 11), "l0"),
        (None, "l2"),  # the slice is not the value
    ]


_FUZZ_POOLS = (
    list("abcAB01_'-., "),
    list("aIİıßſKσςΣǅﬃŉΐ"),
    [chr(c) for c in range(0x0300, 0x0370)],
    [
        "\U0001d165",
        "\U0001d166",
        "\U0001d16d",
        "\U0001d16e",
        "\U0001d172",
        "\u302e",
        "\u302f",
        "\u1715",
        "\u1734",
        "\u1b44",
        "\ua953",
        "\ua9c0",
        "\U000111c0",
        "\U00016ff0",
        "\U00016ff1",
    ],
    ["\u093a", "\ufe0f", "\u200d", "\u0903"],
    ["\U0001d15e", "\U0001d160", "\U0001d1bb", "é", "ǖ", "ṩ"],
    [" ", "\n", "\u00a0", "\u3000", "\u200b"],
    list("김한가中文かカ"),
    list("Ａｂ①㎏ﷺ¼™ﬁ²"),
)


def _fuzz_string(rng: random.Random, low: int, high: int) -> str:
    return "".join(rng.choice(rng.choice(_FUZZ_POOLS)) for _ in range(rng.randint(low, high)))


def test_matching_holds_on_a_wide_unicode_corpus() -> None:
    """Over marks of every kind, casefold expansions, compatibility forms and spaces: the map is the normalized text,
    matching agrees with the presence rule, every span is valid and holds the value, and nothing raises."""
    rng = random.Random(426)
    found = 0
    for _ in range(2_000):
        value = _fuzz_string(rng, 1, 5)
        text = _fuzz_string(rng, 0, 12)
        if rng.random() < 0.6:
            cut = rng.randint(0, len(text))
            text = text[:cut] + value + text[cut:]
        for t in (text, value):
            (plain, origin), (folded, folded_origin) = _mapped(t)
            assert plain == _normalized(t) and folded == plain.casefold()
            assert all(0 <= i < len(t) for i in origin + folded_origin)
        key = _normalized(value)
        leftovers = count_values("", [], text, [value], mode=MatchMode.FOLDED)
        plain = _normalized(text)
        present = _occurs(key, plain, plain.casefold())
        if _source_decides(text):
            continue
        assert any(x.in_output for x in leftovers) is present
        found += present
        for x in leftovers:
            for span in x.output_spans:
                assert 0 <= span.start < span.end <= len(text)
                held = _normalized(text[span.slice])
                assert (key if value_matching.is_short_code(key) else key.casefold()) in (
                    held if value_matching.is_short_code(key) else held.casefold()
                )
    assert found > 150  # matches, not only misses (marks of every kind now end more words)


@pytest.mark.parametrize(
    ("source", "value", "folded", "exact"),
    [
        ("May said she may come.", "May", 2, 1),
        ("Ông Hàn nói hết hạn.", "Hàn", 2, 1),
        ("Alice met Alice.", "Alice", 2, 2),
        ("Mark marked Mark.", "Mark", 2, 2),
    ],
)
def test_exact_mode_counts_only_the_spelling_given(source: str, value: str, folded: int, exact: int) -> None:
    """``EXACT`` matches the value as spelled, whole words; ``FOLDED`` folds case and accents."""
    for mode, expected in ((MatchMode.FOLDED, folded), (MatchMode.EXACT, exact)):
        [leftover] = count_values(source, [], "", [value], mode=mode)
        assert leftover.in_source == expected, mode


@pytest.mark.parametrize(
    ("source", "value", "exact"),
    [
        ("สมชายบอกให้สมชายมา", "สมชาย", 2),
        ("สมชายไปที่สมชาย", "สมชาย", 2),
        ("सीता और राम सीता से मिले", "सीता", 2),
        ("राम ने राम को देखा", "राम", 2),
        (unicodedata.normalize("NFD", "Ông Le nói về Lê."), "Le", 1),
        (unicodedata.normalize("NFD", "éLe met Le."), "Le", 1),
        ("สมกินข้าว สมก", "สมก", 1),
    ],
    ids=[
        "thai-1",
        "thai-2",
        "devanagari-sita",
        "devanagari-ram",
        "nfd-mark-after",
        "nfd-mark-before",
        "unspaced-ends-in-cluster",
    ],
)
def test_exact_mode_never_splits_a_cluster(source: str, value: str, exact: int) -> None:
    """``EXACT`` rejects a match that ends before a combining mark or starts on one, and a whole-word match right after
    a mark; an unspaced match after a mark that belongs to the previous cluster still counts."""
    [leftover] = count_values(source, [], "", [value], mode=MatchMode.EXACT)
    assert leftover.in_source == exact


@pytest.mark.parametrize("mode", list(MatchMode))
def test_count_values_maps_each_text_once_for_every_value(monkeypatch: pytest.MonkeyPatch, mode: MatchMode) -> None:
    """Every value reads the same offset map of each text it searches, so a long row with many values is mapped once
    per text, not once per value."""
    origins: dict[str, set[int]] = {}
    spans = value_matching._KeyMatcher.spans

    def recorded(self: Any, view: Any) -> Any:
        origins.setdefault(view.text, set()).add(id(view.origin))
        return spans(self, view)

    monkeypatch.setattr(value_matching._KeyMatcher, "spans", recorded)
    names = ["Alice", "Bruno", "Chen", "Dara", "Emeka"]
    source = " ".join(f"{name} met {name}." for name in names)
    output = source.replace("Alice", "[NAME]")
    entities = [(Span(source.index(name), source.index(name) + len(name)), "first_name") for name in names]
    leftovers = count_values(source, entities, output, mode=mode)

    assert [x.in_source for x in leftovers] == [2] * len(names)
    assert len(origins) == 2  # one view of the source and one of the output (folded mode searches casefolded text)
    assert all(len(ids) == 1 for ids in origins.values())


@pytest.mark.parametrize(
    ("source", "value", "folded", "exact"),
    [
        pytest.param("Ông Lê đến.", "Le", 1, 0, id="nfd-le-in-le-circumflex"),
        pytest.param("สมชายบอกให้สมชายมา", "สมชาย", 2, 2, id="thai-repeat-after-tone-mark"),
        pytest.param("सीता आई। सीता गई।", "सीता", 2, 2, id="devanagari-whole"),
        pytest.param("सीता आई।", "स", 0, 0, id="devanagari-prefix-before-vowel-sign"),
        pytest.param("Ａlice called.", "Alice", 1, 0, id="fullwidth"),
        pytest.param("Mary\nJane called.", "Mary Jane", 1, 0, id="newline-inside-value"),
        pytest.param("May said she may come.", "May", 2, 1, id="may"),
        pytest.param("Ông Hàn nói hết hạn.", "Hàn", 2, 1, id="han-han"),
        pytest.param("user emma_kovacs logged in", "Emma", 1, 0, id="underscore-is-a-boundary"),
    ],
)
def test_pipeline_cases(source: str, value: str, folded: int, exact: int) -> None:
    """The spike's hard cases, in both pipeline configurations."""
    for mode, expected in ((MatchMode.FOLDED, folded), (MatchMode.EXACT, exact)):
        [leftover] = count_values(source, [], "", [value], mode=mode)
        assert leftover.in_source == expected, mode


def test_each_step_agrees_with_its_aligned_form() -> None:
    """A step's plain form (used for keys) equals its aligned form (used for texts), and NFKD matches ``unicodedata``
    on the whole string."""
    rng = random.Random(911)
    steps = {type(s): s for m in MatchMode for s in value_matching._PIPELINES[m].normalizers}
    for _ in range(5_000):
        text = _fuzz_string(rng, 0, 12)
        for mode in MatchMode:
            chars = [(c, i, i) for i, c in enumerate(text)]
            plain = text
            for step in value_matching._PIPELINES[mode].normalizers:
                chars, plain = step.aligned(chars), step.text(plain)
                assert "".join(c for c, _, _ in chars) == plain, (mode, step)
                assert all(0 <= i <= j < len(text) for _, i, j in chars), (mode, step)
        assert value_matching._Nfkd.text(text) == unicodedata.normalize("NFKD", text)
        assert value_matching._Nfc.text(text) == unicodedata.normalize("NFC", text)
    assert value_matching._Nfc in steps


@pytest.mark.parametrize(
    ("source", "value", "folded", "exact"),
    [
        pytest.param("राम ने रामायण पढ़ी।", "राम", 1, 1, id="spacing-vowel-sign-after"),
        pytest.param("सीता और राम आए।", "स", 0, 0, id="folded-prefix-inside-a-word"),
        pytest.param("Bob⃝ met Bob.", "Bob", 1, 1, id="enclosing-mark-after"),
    ],
)
def test_a_mark_or_joiner_next_to_a_value_blocks_a_match(source: str, value: str, folded: int, exact: int) -> None:
    """A spacing mark (Mc) or an enclosing mark (Me) right after a value continues its cluster, so that occurrence is not
    the value, in either mode."""
    for mode, expected in ((MatchMode.FOLDED, folded), (MatchMode.EXACT, exact)):
        [leftover] = count_values(source, [], "", [value], mode=mode)
        assert leftover.in_source == expected, mode


@pytest.mark.parametrize(
    ("source", "value", "folded", "exact"),
    [
        pytest.param(
            "\u0639\u0644\u06cc\u200c\u0647\u0627 \u0648 \u0639\u0644\u06cc",
            "\u0639\u0644\u06cc",
            2,
            2,
            id="zwnj-after",
        ),
        pytest.param(
            "\u0930\u093e\u092e\u200c \u0906\u092f\u093e", "\u0930\u093e\u092e", 1, 1, id="zwnj-after-devanagari"
        ),
        pytest.param("\u0600123 and 123", "123", 2, 2, id="prepend-before"),
        pytest.param("\U0001f44d\U0001f3fd and \U0001f44d", "\U0001f44d", 2, 2, id="emoji-modifier-after"),
        pytest.param("\u1019\u1031\u102c\u1004\u103a", "\u1019\u1031", 0, 0, id="myanmar-vowel-sign-other"),
        pytest.param("\u1000\u1002\u102b", "\u1000\u1002", 0, 0, id="myanmar-tall-aa"),
        pytest.param("\u0301Le met Le.", "\u0301Le", 2, 0, id="mark-at-text-start"),
    ],
)
def test_only_marks_spacing_marks_and_zwj_glue(source: str, value: str, folded: int, exact: int) -> None:
    """A zero-width non-joiner, a Prepend character or an emoji modifier next to a value does not block it; a Myanmar
    spacing mark (UAX #29 class Other) does, and no match starts on a mark, even at the start of the text."""
    for mode, expected in ((MatchMode.FOLDED, folded), (MatchMode.EXACT, exact)):
        leftovers = count_values(source, [], "", [value], mode=mode)
        assert sum(x.in_source for x in leftovers) == expected, mode


def test_thai_sara_am_blocks_both_matches() -> None:
    """SARA AM (U+0E33) is a spacing mark, so it blocks ``EXACT``; NFKD splits it into NIKHAHIT, a Thai vowel sign that
    ``FOLDED`` keeps and that glues, so it blocks the folded match too."""
    source = "\u0e2a\u0e21\u0e0a\u0e32\u0e22\u0e33"
    value = "\u0e2a\u0e21\u0e0a\u0e32\u0e22"
    assert count_values(source, [], "", [value], mode=MatchMode.EXACT)[0].in_source == 0
    assert count_values(source, [], "", [value], mode=MatchMode.FOLDED)[0].in_source == 0


# The Unicode survey's cases (UNICODE-SURVEY.md) with the ruled result. A joiner or variation selector after a letter
# does not block a name; after an emoji or a mark it keeps the sequence whole. FOLDED drops invisible format characters,
# and a dropped zero-width space or word joiner still separates two words.
@pytest.mark.parametrize(
    ("source", "value", "exact", "folded"),
    [
        pytest.param("#\ufe0f\u20e3 and #", "#", 1, 1, id="keycap-hash"),
        pytest.param("Alice\ufe0fb met Alice", "Alice", 1, 1, id="vs16-then-letter"),
        pytest.param("Alice\ufe0f met Alice", "Alice", 2, 2, id="vs16-then-space"),
        pytest.param("\u2764\ufe0fAna met Ana", "Ana", 2, 2, id="vs16-before-name"),
        pytest.param("Ana\u200d\U0001f469 met Ana.", "Ana", 2, 2, id="zwj-name-emoji"),
        pytest.param("\U0001f468\u200d\U0001f469\u200d\U0001f467 Ana", "\U0001f469", 0, 0, id="zwj-family-part"),
        pytest.param("Ana\U0001f468\u200d\U0001f469\u200d\U0001f467", "Ana", 1, 1, id="zwj-name-before-family"),
        pytest.param("Dr Ana \U0001f469\u200d\u2695\ufe0f", "\U0001f469", 0, 0, id="zwj-profession-part"),
        pytest.param("Ana \U0001f3f3\ufe0f\u200d\U0001f308", "\U0001f3f3", 0, 0, id="zwj-flag-part"),
        pytest.param("Ana\U0001f44b\U0001f3fd and Ana", "Ana", 2, 2, id="skin-name"),
        pytest.param("\U0001f44b\U0001f3fd hi", "\U0001f44b", 1, 1, id="skin-part"),
        pytest.param("Ana\u2764\ufe0f Ana", "Ana", 2, 2, id="vs16-name"),
        pytest.param("I \u2764\ufe0f it", "\u2764", 0, 1, id="vs16-part"),
        pytest.param("call \u260e\ufe0e now", "\u260e", 0, 1, id="vs15-part"),
        pytest.param("Ana\ufe0f met Ana", "Ana", 2, 2, id="vs16-after-name"),
        pytest.param("Room 1\ufe0f\u20e3 and room 1", "1", 1, 1, id="keycap-digit"),
        pytest.param("Ana1\ufe0f\u20e3", "Ana", 0, 0, id="keycap-name"),
        pytest.param("\U0001f1fa\U0001f1f8\U0001f1eb\U0001f1f7", "\U0001f1f8\U0001f1eb", 1, 1, id="ri-split"),
        pytest.param("Ana\U0001f1eb\U0001f1f7 and Ana", "Ana", 2, 2, id="ri-name"),
        pytest.param(
            "\U0001f3f4\U000e0067\U000e0062\U000e0073\U000e0063\U000e0074\U000e007f Ana",
            "\U0001f3f4",
            1,
            1,
            id="tag-part",
        ),
        pytest.param(
            "Ana\U0001f3f4\U000e0067\U000e0062\U000e0073\U000e0063\U000e0074\U000e007f", "Ana", 1, 1, id="tag-name"
        ),
        pytest.param(
            "\u0639\u0644\u06cc\u200c\u0647\u0627 \u0648 \u0639\u0644\u06cc",
            "\u0639\u0644\u06cc",
            2,
            2,
            id="zwnj-persian",
        ),
        pytest.param("\u0930\u093e\u092e\u200c \u0906\u092f\u093e", "\u0930\u093e\u092e", 1, 1, id="zwnj-hindi"),
        pytest.param(
            "\u0930\u093e\u092e\u094d\u092f\u093e \u0914\u0930 \u0930\u093e\u092e",
            "\u0930\u093e\u092e",
            1,
            1,
            id="virama-after",
        ),
        pytest.param("\u0915\u094d\u200d\u0937 \u0915\u094d", "\u0915\u094d", 1, 1, id="virama-zwj"),
        pytest.param("Jose\u0301\u200d said hi", "Jos\u00e9", 0, 1, id="accent-zwj"),
        pytest.param("\u0915\u094d\u0937\u093e", "\u0915", 0, 0, id="conjunct-prefix"),
        pytest.param(
            "\u0e2a\u0e21\u0e0a\u0e32\u0e22\u0e1a\u0e2d\u0e01\u0e43\u0e2b\u0e49\u0e2a\u0e21\u0e0a\u0e32\u0e22\u0e21\u0e32",
            "\u0e2a\u0e21\u0e0a\u0e32\u0e22",
            2,
            2,
            id="thai-tone",
        ),
        pytest.param("\u0e2a\u0e21\u0e0a\u0e32\u0e22\u0e33", "\u0e2a\u0e21\u0e0a\u0e32\u0e22", 0, 0, id="thai-sara-am"),
        pytest.param("\u1019\u1031\u102c\u1004\u103a", "\u1019\u1031", 0, 0, id="myanmar-vowel"),
        pytest.param("Jose\u0301 and Jose", "Jose", 1, 2, id="latin-nfd"),
        pytest.param("Ana\u0301 met Ana", "Ana", 1, 2, id="latin-mark-after"),
        pytest.param("\uff21\uff4c\uff49\uff43\uff45 met Alice", "Alice", 1, 2, id="fullwidth"),
        pytest.param("\ufb01ona and fiona", "fiona", 1, 2, id="ligature"),
        pytest.param("Ana\u00b2 met Ana", "Ana", 1, 1, id="superscript"),
        pytest.param("\u200fAna\u200e said hi", "Ana", 1, 1, id="lrm"),
        pytest.param("\u2067Ana\u2069 said hi", "Ana", 1, 1, id="isolate"),
        pytest.param("Ana\u2060Lee and Ana", "Ana", 2, 2, id="word-joiner"),
        pytest.param("An\u00ada met Ana", "Ana", 1, 2, id="soft-hyphen-inside"),
        pytest.param("Ana\u00ad met Ana", "Ana", 2, 2, id="soft-hyphen-after"),
        pytest.param("\ufeffAna met Ana", "Ana", 2, 2, id="bom"),
        pytest.param("Ana\u200bLee and Ana", "Ana", 2, 2, id="zwsp"),
        pytest.param("A\u200bna met Ana", "Ana", 1, 2, id="zwsp-inside"),
        pytest.param("A\u2060na met Ana", "Ana", 1, 2, id="wj-inside"),
        pytest.param("Ana\u00adlyn met", "Ana", 1, 0, id="soft-hyphen-joins-a-word"),
    ],
)
def test_unicode_survey_cases(source: str, value: str, exact: int, folded: int) -> None:
    for mode, expected in ((MatchMode.EXACT, exact), (MatchMode.FOLDED, folded)):
        leftovers = count_values(source, [], "", [value], mode=mode)
        assert sum(x.in_source for x in leftovers) == expected, mode


@pytest.mark.parametrize(
    ("source", "folded"),
    [
        pytest.param("Alice\u200db", 0, id="joiner-then-letter"),
        pytest.param("Alice\u200db x\u200b", 0, id="joiner-then-letter-with-a-break-elsewhere"),
        pytest.param("Alice\u200bb", 1, id="break-at-the-edge"),
        pytest.param("Alice\u200d\u200bb", 1, id="joiner-then-break-at-the-edge"),
    ],
)
def test_a_break_relaxes_only_the_edge_it_stands_at(source: str, folded: int) -> None:
    """A dropped zero-width space separates words only where it stood: one elsewhere in the text does not make a
    joiner followed by a letter a word edge."""
    assert count_values(source, [], "", ["Alice"], mode=MatchMode.FOLDED)[0].in_source == folded


def test_ascii_views_agree_with_the_aligned_steps() -> None:
    """The ASCII fast path in ``_Pipeline.views`` gives the text and source indexes the aligned steps give, over every
    ASCII character, so a step that changes ASCII text fails here until the fast path accounts for it."""
    rng = random.Random(1203)
    alphabet = [chr(i) for i in range(128)]
    for _ in range(10_000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 14)))
        for mode in MatchMode:
            pipeline = value_matching._PIPELINES[mode]
            chars = [(c, i, i) for i, c in enumerate(text)]
            for step in pipeline.normalizers:
                chars = step.aligned(chars)
            folded = value_matching._casefold(chars) if pipeline.fold_case else chars
            cased_view, folded_view = pipeline.views(text)
            assert (
                (cased_view.text, list(cased_view.origin)),
                (folded_view.text, list(folded_view.origin)),
            ) == (
                ("".join(c for c, _, _ in chars), [i for _, i, _ in chars]),
                ("".join(c for c, _, _ in folded), [i for _, i, _ in folded]),
            ), (mode, repr(text))


def test_word_edges_agree_with_the_word_pattern() -> None:
    """``_word_edges``, checked in place, accepts a candidate exactly when ``(?<!_WORD)key(?!_JOINED_WORD)`` matches
    there, next to joiners, variation selectors, marks, digits and letters of several scripts."""
    rng = random.Random(1204)
    pool = [*"aA1_ .-'ß²", "\u200d", "\ufe0e", "\ufe0f", "\u0301", "\u0903", "\u093f", "\u0660", "\u2160", "\u4e00"]
    checked = 0
    for _ in range(20_000):
        key = "".join(rng.choice(pool) for _ in range(rng.randint(1, 3)))
        text = "".join(rng.choice(pool) for _ in range(rng.randint(0, 5)))
        text += key + "".join(rng.choice(pool) for _ in range(rng.randint(0, 5)))
        pattern = regex.compile(
            f"(?<!{value_matching._WORD})" + regex.escape(key) + f"(?!{value_matching._JOINED_WORD})"
        )
        for start in value_matching.occurrences(text, key):
            checked += 1
            expected = pattern.match(text, start) is not None
            assert value_matching._word_edges(text, start, start + len(key)) == expected, (key, text, start)
    assert checked > 20_000


def test_leftover_key_type_has_a_public_name_and_is_documented() -> None:
    """``Leftover.key`` is typed ``MatchKey`` at ``anonymizer.engine.value_matching``, and every ``Leftover`` field
    is named where the docs list them."""
    import dataclasses
    import typing
    from pathlib import Path

    import anonymizer
    from anonymizer import Leftover, MatchKey
    from anonymizer.engine import value_matching as engine_matching

    assert {"Leftover", "MatchKey"} <= set(anonymizer.__all__)
    assert Leftover is engine_matching.Leftover and MatchKey is engine_matching.MatchKey

    assert typing.get_type_hints(Leftover)["key"] is MatchKey
    fields = [field.name for field in dataclasses.fields(Leftover)]
    assert "key" in fields
    docs = Path(__file__).resolve().parents[2] / "docs" / "concepts"
    for page in ("replace.md", "replace.mdx", "rewrite.md", "rewrite.mdx"):
        text = (docs / page).read_text(encoding="utf-8")
        listing = text[text.index("`result.leftovers(row)` returns") :][:1200]
        assert all(f"`{name}`" in listing for name in fields), page


# --- NARROW: NFC and collapsed whitespace, case kept ------------------------------------------------------------------

_NFD_NAME = unicodedata.normalize("NFD", "Nguyễn Văn Lê")
_NFC_NAME = unicodedata.normalize("NFC", "Nguyễn Văn Lê")


def _narrow_spans(value: str, text: str) -> list[tuple[int, int]]:
    found = value_matching.matcher(MatchMode.NARROW).match([value], text, "")
    return [(s.start, s.end) for f in found.values() for s in f.source]


@pytest.mark.parametrize(
    ("value", "text"),
    [
        pytest.param(_NFC_NAME, f"Gặp {_NFD_NAME}.", id="nfc-value-in-nfd-text"),
        pytest.param(_NFD_NAME, f"Gặp {_NFC_NAME}.", id="nfd-value-in-nfc-text"),
    ],
)
def test_narrow_matches_across_normalization_forms_with_the_marks_inside_the_span(value: str, text: str) -> None:
    """A value and a text in different normalization forms match, and the span ends after the last trailing mark, on a
    cluster edge."""
    assert count_values(text, [], "", [value], mode=MatchMode.EXACT)[0].in_source == 0
    [(start, end)] = _narrow_spans(value, text)
    assert unicodedata.normalize("NFC", text[start:end]) == _NFC_NAME
    assert value_matching._cluster_edge(text, start) and value_matching._cluster_edge(text, end)


def test_narrow_keeps_the_start_of_a_value_that_begins_with_a_composed_character() -> None:
    value = unicodedata.normalize("NFC", "Ếch Bảo")
    text = "Hỏi " + unicodedata.normalize("NFD", value) + " nhé"
    [(start, end)] = _narrow_spans(value, text)
    assert (start, end) == (4, len(text) - 4)


@pytest.mark.parametrize("space", ["\u00a0", "\u202f", "  ", "\n"])
def test_narrow_collapses_any_whitespace_run(space: str) -> None:
    text = f"Ask Mary{space}Jane now."
    assert count_values(text, [], "", ["Mary Jane"], mode=MatchMode.EXACT)[0].in_source == 0
    assert _narrow_spans("Mary Jane", text) == [(4, 9 + len(space) - 1 + 4)]
    assert _narrow_spans(f"Mary{space}Jane", "Ask Mary Jane now.") == [(4, 13)]


@pytest.mark.parametrize(
    ("value", "text"),
    [
        pytest.param("alice", "Ask Alice.", id="case-kept"),
        pytest.param("राम", "रामू आया।", id="vowel-sign-continues-the-word"),
        pytest.param("मरा", "मेरा घर", id="different-letters"),
        pytest.param("Alice", "Ask \uff21lice.", id="fullwidth"),
        pytest.param("office", "the \ufb03ce", id="ligature"),
        pytest.param("AnaLee", "Ana\u200bLee", id="zero-width-space-stays"),
        pytest.param("Jose", "Jose\u0301", id="no-mark-stripping"),
    ],
)
def test_narrow_does_not_match(value: str, text: str) -> None:
    assert _narrow_spans(value, text) == []


def test_a_zero_width_space_still_separates_words_for_exact() -> None:
    """ "Ana" is found at tier 1 (``EXACT``) in "Ana\u200bLee"; the joined value is unlocated in every case-keeping mode."""
    text = "Ana\u200bLee"
    assert count_values(text, [], "", ["Ana"], mode=MatchMode.EXACT)[0].in_source == 1
    assert count_values(text, [], "", ["AnaLee"], mode=MatchMode.EXACT)[0].in_source == 0
    assert _narrow_spans("AnaLee", text) == []


@pytest.mark.parametrize(
    ("value", "runs"),
    [
        ("Patel", 1),
        ("Ruiz-Castillo", 2),
        ("O'Brien", 2),
        ("J. Smith", 2),
        ("jdoe_42", 2),
        ("  Erin \n Quill ", 2),
        ("José-María", 2),
        ("山田太郎", 2),
        ("太郎", 1),
        ("健太郎", 2),
        ("マイケル", 1),
        ("マイケル・ジョーダン", 2),
        ("สมชาย ใจดี", 2),
        ("carol@example.com", 3),
        ("", 0),
    ],
)
def test_word_runs_counts_the_folded_words(value: str, runs: int) -> None:
    assert word_runs(value) == runs


_SET_VALUES = [
    "Erin Quill",
    "carol@example.com",
    "O'Brien",
    "W3916020",
    "山田太郎",
    "ID",
    "José Ruiz",
    "****",
    "---",
    "Mira\U0001d16d\u093a\u1b44 Smith",  # normalizing twice reorders its marks
]
_SET_TEXTS = [
    "Zed Erin Quill",
    "zed erin  quill.",
    "ErinQuill",
    "Erin Quills",
    "mail CAROL@Example.com now",
    "carol@example.community",
    "o'brien",
    "OBrien",
    "w3916020x",
    "order W3916020",
    "山田太郎さん",
    "my ID",
    "my id",
    "Jose ruiz",
    "Erin​Quill",
    "Erin­Quill",
    "Zed Mira\U0001d16d\u093a\u1b44 Smith called",
    "",
]


@pytest.mark.parametrize("text", _SET_TEXTS)
def test_folded_values_agree_with_the_folded_matcher(text: str) -> None:
    folded = value_matching.matcher(MatchMode.FOLDED)
    expected = any(found.source for found in folded.match(_SET_VALUES, text, "").values())
    assert FoldedValues(_SET_VALUES).holds(text) is expected
    for value in _SET_VALUES:
        found = folded.match([value], text, "").get(folded.key(value))
        single = found is not None and bool(found.source)
        assert FoldedValues([value]).holds(text) is single


def test_folded_values_agree_with_the_folded_matcher_on_random_mark_orders() -> None:
    # Random values over marks of ``_ALPHABET``, a virama, a zero-width space and a soft hyphen; fixed seed.
    alphabet = [
        *"aBé -_\u0301\U0001d165\U0001d16d\U0001d16e\U0001d160\u302e\u1715\ua953\U00016ff0\u093a\ufe0f\u1b44\u200b\u00ad"
    ]
    folded, rng = value_matching.matcher(MatchMode.FOLDED), random.Random(7)
    for _ in range(500):
        value = "Mi" + "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 6))) + rng.choice(["", " Smith"])
        if not folded.judges(value):
            continue
        for text in (f"Zed {value} called.", value, f"x{value}y"):
            found = folded.match([value], text, "").get(folded.key(value))
            assert FoldedValues([value]).holds(text) is (found is not None and bool(found.source)), (value, text)


def test_folded_values_holds_nothing_when_empty() -> None:
    assert not FoldedValues([]).holds("anything")
    assert not FoldedValues(["", " "])
