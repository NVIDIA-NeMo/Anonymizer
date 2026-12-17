# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Views of one long Record text: the split, the cut-edge filter and the overlap merge."""

from __future__ import annotations

import random

import pytest
import regex

from anonymizer.engine.detection.views import (
    ViewRange,
    merge_view_entities,
    shift_view_entities,
    split_views,
    touches_cut_edge,
)


def _text(lines: int = 400) -> str:
    return "".join(f"line {n} " + "word " * 28 + "\n" for n in range(lines))


def _cluster_edges(text: str) -> set[int]:
    return {match.end() for match in regex.finditer(r"\X", text)} | {0}


def _assert_partition(text: str, views: list[ViewRange], *, max_chars: int, overlap: int) -> None:
    assert views[0].own_start == 0 and views[-1].own_end == len(text)
    assert all(a.own_end == b.own_start for a, b in zip(views, views[1:], strict=False))
    assert [v.index for v in views] == list(range(len(views)))
    for view in views:
        assert view.read_start <= view.own_start < view.own_end <= view.read_end
        assert view.own_start - view.read_start <= overlap and view.read_end - view.own_end <= overlap
        assert view.read_end - view.read_start <= max_chars


def test_a_short_text_is_one_view_of_the_whole_text() -> None:
    assert split_views("abc", max_chars=10, overlap_chars=2) == [ViewRange(0, 0, 3, 0, 3)]
    assert split_views("abc", max_chars=0, overlap_chars=0) == [ViewRange(0, 0, 3, 0, 3)]


@pytest.mark.parametrize(("max_chars", "overlap"), [(8000, 800), (2000, 0), (1000, 499), (5000, 100)])
def test_owned_ranges_partition_the_text_and_read_ranges_fit(max_chars: int, overlap: int) -> None:
    text = _text()
    views = split_views(text, max_chars=max_chars, overlap_chars=overlap)
    _assert_partition(text, views, max_chars=max_chars, overlap=overlap)
    assert views == split_views(text, max_chars=max_chars, overlap_chars=overlap)


def test_owned_ranges_end_after_a_line_end_when_one_is_near() -> None:
    text = _text()
    views = split_views(text, max_chars=8000, overlap_chars=800)
    assert all(text[view.own_end - 1] == "\n" for view in views[:-1])


def test_owned_ranges_end_after_whitespace_when_no_line_end_is_near() -> None:
    # The first view's budget is 90 characters; the nominal cut at 90 falls inside "abcdefg", so the cut moves back to
    # after the space at 87.
    text = "abcdefg " * 50
    views = split_views(text, max_chars=100, overlap_chars=10)
    assert views[0].own_end == 88
    assert all(text[view.own_end - 1] == " " for view in views[:-1])


def test_a_line_end_outside_the_near_window_loses_to_whitespace_inside_it() -> None:
    # The near window of the first cut is [72, 90]; the line end at 1 is far behind it.
    text = "a\n" + "abcdefg " * 50
    views = split_views(text, max_chars=100, overlap_chars=10)
    assert views[0].own_end == 90
    assert text[views[0].own_end - 1] == " "


def test_text_without_separators_is_cut_at_the_nominal_point() -> None:
    views = split_views("x" * 25_000, max_chars=10_000, overlap_chars=1_000)
    assert [(v.own_start, v.own_end) for v in views] == [(0, 9_000), (9_000, 17_000), (17_000, 25_000)]


def test_overlap_must_be_less_than_half_the_view() -> None:
    with pytest.raises(ValueError, match="overlap"):
        split_views("x" * 100, max_chars=10, overlap_chars=5)


_ALPHABET = ["a", "b", " ", "\n", "\t", "\r\n", "가", "漢", "ก", "é", "กิ่", "👩‍💻", "🇯🇵"]


def test_partition_invariants_hold_over_random_texts_and_sizes() -> None:
    rng = random.Random(20261217)
    for _ in range(300):
        text = "".join(rng.choice(_ALPHABET) for _ in range(rng.randint(0, 600)))
        max_chars = rng.randint(1, 200)
        overlap = rng.randint(0, (max_chars - 1) // 2)
        views = split_views(text, max_chars=max_chars, overlap_chars=overlap)
        if len(text) <= max_chars:
            assert views == [ViewRange(0, 0, len(text), 0, len(text))]
            continue
        edges = _cluster_edges(text)
        assert all(view.own_end in edges for view in views)
        widest = max(len(match.group()) for match in regex.finditer(r"\X", text))
        if widest <= max_chars - 2 * overlap:
            _assert_partition(text, views, max_chars=max_chars, overlap=overlap)
        assert views == split_views(text, max_chars=max_chars, overlap_chars=overlap)


@pytest.mark.parametrize(
    "unit",
    [
        "가나다라마바사",  # Korean, no spaces
        "漢字仮名交じり文",  # Han and kana
        "ภาษาไทยไม่เว้นวรรค",  # Thai, with combining vowels and tone marks
        "é̂ö",  # Latin with stacked combining marks
        "👩‍💻👨‍👩‍👧‍👦🇯🇵",  # ZWJ sequences and a flag
    ],
)
def test_unspaced_text_cuts_on_a_grapheme_cluster_edge(unit: str) -> None:
    text = unit * 300
    edges = _cluster_edges(text)
    views = split_views(text, max_chars=97, overlap_chars=10)
    assert len(views) > 1
    assert all(view.own_end in edges for view in views)
    _assert_partition(text, views, max_chars=97, overlap=10)


def test_a_space_before_a_combining_mark_is_not_a_cut() -> None:
    # " ́" is one grapheme cluster, so the cut may not fall after the space.
    text = ("x" * 9 + " ́") * 50
    views = split_views(text, max_chars=40, overlap_chars=5)
    edges = _cluster_edges(text)
    assert all(view.own_end in edges for view in views)
    assert all(text[view.own_end - 1] != " " for view in views[:-1])


def test_entities_shift_to_record_offsets_and_cut_edges_drop() -> None:
    view = ViewRange(index=1, read_start=100, read_end=200, own_start=110, own_end=190)
    raw = [
        {"text": "a", "label": "x", "start": 0, "end": 4},  # touches the left cut edge
        {"text": "b", "label": "x", "start": 10, "end": 14},
        {"text": "c", "label": "x", "start": 96, "end": 100},  # touches the right cut edge
        {"text": "d", "label": "x", "start": "1", "end": 2},  # not integers
    ]
    shifted, dropped = shift_view_entities(view, raw, text_length=1000)
    assert [(e["start"], e["end"]) for e in shifted] == [(110, 114)]
    assert dropped == 2
    # At the edges of the text nothing is cut.
    whole = ViewRange(index=0, read_start=0, read_end=100, own_start=0, own_end=100)
    assert not touches_cut_edge(whole, 0, 100, text_length=100)
    with pytest.raises(ValueError, match="ends past view"):
        shift_view_entities(view, [{"start": 90, "end": 101}], text_length=1000)


def test_a_span_on_a_cut_edge_is_dropped_by_one_view_and_read_whole_by_its_neighbour() -> None:
    text = _text(40)
    views = split_views(text, max_chars=400, overlap_chars=60)
    first, second = views[0], views[1]
    # A value straddling the first view's right read edge.
    start, end = first.read_end - 4, first.read_end + 4
    value = text[start:end]

    def local(view: ViewRange) -> list[dict[str, object]]:
        return [{"label": "x", "start": start - view.read_start, "end": min(end, view.read_end) - view.read_start}]

    kept_first, dropped_first = shift_view_entities(first, local(first), text_length=len(text))
    kept_second, dropped_second = shift_view_entities(second, local(second), text_length=len(text))
    assert (kept_first, dropped_first) == ([], 1)
    assert dropped_second == 0
    assert [(e["start"], e["end"]) for e in kept_second] == [(start, end)]
    assert text[kept_second[0]["start"] : kept_second[0]["end"]] == value


def test_overlap_duplicates_merge_on_span_and_label_keeping_the_highest_score() -> None:
    first = [{"start": 5, "end": 9, "label": "Email", "score": 0.4}, {"start": 1, "end": 3, "label": "x"}]
    second = [
        {"start": 5, "end": 9, "label": "email", "score": 0.9},
        {"start": 5, "end": 9, "label": "url", "score": 0.1},
    ]
    merged, duplicates = merge_view_entities([first, second])
    assert duplicates == 1
    assert [(e["start"], e["end"], e["label"], e.get("score")) for e in merged] == [
        (1, 3, "x", None),
        (5, 9, "email", 0.9),
        (5, 9, "url", 0.1),
    ]


def test_a_lower_score_from_the_later_view_does_not_replace_the_held_one() -> None:
    merged, duplicates = merge_view_entities(
        [[{"start": 0, "end": 2, "label": "x", "score": 0.8}], [{"start": 0, "end": 2, "label": "x", "score": 0.2}]]
    )
    assert duplicates == 1
    assert [e["score"] for e in merged] == [0.8]


def test_equal_scores_keep_the_earlier_view_entry() -> None:
    merged, duplicates = merge_view_entities(
        [
            [{"start": 0, "end": 2, "label": "x", "score": 0.5, "view": 0}],
            [{"start": 0, "end": 2, "label": "x", "score": 0.5, "view": 1}],
        ]
    )
    assert duplicates == 1
    assert [e["view"] for e in merged] == [0]
