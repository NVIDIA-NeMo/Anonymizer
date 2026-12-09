# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A built-in repeat that straddles a kept or an earlier added span gets one span over their union (its cover),
labelled with the label of the cover's longest original part, ties broken by the smaller label key."""

from __future__ import annotations

import tracemalloc

import pytest

from anonymizer.engine.detection.repeat_spans import repeat_spans
from anonymizer.engine.schemas import EntitiesSchema, EntitySchema
from anonymizer.engine.value_matching import normalized


def _kept(text: str, *spans: tuple[str, str, int]) -> EntitiesSchema:
    """``(value, label, nth occurrence)`` as kept spans of ``text``."""
    entities = []
    for value, label, nth in spans:
        at = -1
        for _ in range(nth + 1):
            at = text.index(value, at + 1)
        entities.append(EntitySchema(value=value, label=label, start_position=at, end_position=at + len(value)))
    return EntitiesSchema(entities=entities)


def _added(text: str, kept: EntitiesSchema, labels: dict[str, str]) -> list[tuple[str, str]]:
    added = repeat_spans(text, kept, list(labels), {normalized(v): label for v, label in labels.items()})
    assert all(a.source == "repeat" and text[a.start_position : a.end_position] == a.value for a in added)
    return [(a.value, a.label) for a in added]


def _outermost(text: str, kept: EntitiesSchema, labels: dict[str, str]) -> list[tuple[str, str]]:
    """The added spans no other added span contains: what the detect step's collapse keeps."""
    added = repeat_spans(text, kept, list(labels), {normalized(v): label for v, label in labels.items()})
    return [
        (a.value, a.label)
        for a in added
        if not any(
            b is not a
            and b.start_position <= a.start_position
            and a.end_position <= b.end_position
            and (b.end_position - b.start_position) > (a.end_position - a.start_position)
            for b in added
        )
    ]


def test_the_union_takes_the_label_of_its_longest_part_every_time_it_occurs() -> None:
    """The second "New York University" is two occurrences: "New York" is added first (it straddles nothing), then
    "York University" straddles it. Labelling by the first straddled span would make it a city; by the longest part
    it is an organization both times."""
    text = "New York University is in New York. New York University was founded in 1831."
    kept = _kept(text, ("York University", "organization", 0), ("New York", "city", 1))
    labels = {"York University": "organization", "New York": "city"}
    assert _outermost(text, kept, labels) == [
        ("New York University", "organization"),
        ("New York University", "organization"),
    ]


@pytest.mark.parametrize(
    "kept_first",
    [("Ann Lee", "full_name"), ("Lee Hospital", "organization")],
    ids=["name-kept", "hospital-kept"],
)
def test_the_union_label_does_not_depend_on_which_part_comes_first(kept_first: tuple[str, str]) -> None:
    text = "Ann Lee Hospital, Ann Lee and Lee Hospital."
    value, label = kept_first
    kept = _kept(text, (value, label, 0))
    labels = {"Ann Lee": "full_name", "Lee Hospital": "organization"}
    assert ("Ann Lee Hospital", "organization") in _outermost(text, kept, labels)
    assert ("Ann Lee Hospital", "full_name") not in _added(text, kept, labels)


def test_an_occurrence_straddling_two_kept_spans_covers_all_three() -> None:
    text = "Mary Ann Lee Jo. Ann Lee."
    kept = _kept(text, ("Mary Ann", "first_name", 0), ("Lee Jo", "last_name", 0))
    labels = {"Mary Ann": "first_name", "Lee Jo": "last_name", "Ann Lee": "full_name"}
    assert _outermost(text, kept, labels) == [("Mary Ann Lee Jo", "first_name"), ("Ann Lee", "full_name")]


def test_a_cover_that_straddles_an_earlier_cover_absorbs_its_original_parts() -> None:
    """Transitive: "Ann Lee" straddles "Mary Ann" (cover "Mary Ann Lee"), then "Lee Jo" straddles that cover. The
    final cover is labelled by the original parts ("Mary Ann" is longest), never by the earlier cover's length."""
    text = "Mary Ann Lee Jo. Ann Lee. Lee Jo."
    kept = _kept(text, ("Mary Ann", "first_name", 0))
    labels = {"Mary Ann": "first_name", "Ann Lee": "full_name", "Lee Jo": "last_name"}
    assert _outermost(text, kept, labels)[0] == ("Mary Ann Lee Jo", "first_name")


def test_equal_length_parts_take_the_smaller_label_key() -> None:
    text = "Ann Lee Joe. Lee Joe."
    kept = _kept(text, ("Ann Lee", "last_name", 0))
    labels = {"Ann Lee": "last_name", "Lee Joe": "first_name"}
    assert _outermost(text, kept, labels)[0] == ("Ann Lee Joe", "first_name")


def test_an_unspaced_script_repeat_straddling_a_kept_span_is_unioned() -> None:
    text = "王小明天跑步。王小明说。"
    kept = _kept(text, ("明天", "date", 0), ("王小明", "first_name", 1))
    labels = {"明天": "date", "王小明": "first_name"}
    assert _outermost(text, kept, labels) == [("王小明天", "first_name")]


_STRADDLE_CHAIN = "Lee Mary York Mary met Ann. Lee Mary York Mary left."
_STRADDLE_CHAIN_LABELS = {"York Mary": "city", "Lee Mary York": "first_name", "Mary York Mary": "organization"}


def test_the_union_label_counts_an_occurrence_processed_after_its_cover_formed() -> None:
    """At the first position "Mary York Mary" lies inside the cover "Lee Mary York" and the kept "York Mary" make; at
    the second it is one of three occurrences. It is the longest part both times, so both unions are organizations."""
    kept = _kept(_STRADDLE_CHAIN, ("York Mary", "city", 0))
    assert set(_outermost(_STRADDLE_CHAIN, kept, _STRADDLE_CHAIN_LABELS)) == {("Lee Mary York Mary", "organization")}


def test_identical_covers_get_one_label() -> None:
    kept = _kept(_STRADDLE_CHAIN, ("York Mary", "city", 0))
    added = repeat_spans(
        _STRADDLE_CHAIN,
        kept,
        list(_STRADDLE_CHAIN_LABELS),
        {normalized(v): label for v, label in _STRADDLE_CHAIN_LABELS.items()},
    )
    by_extent: dict[tuple[int, int], set[str]] = {}
    for a in added:
        by_extent.setdefault((a.start_position, a.end_position), set()).add(a.label)
    assert all(len(labels) == 1 for labels in by_extent.values()), by_extent


def test_overlapping_repeats_do_bounded_work() -> None:
    """Each repeat of ``Ann Ann Ann Ann`` straddles the previous cover; the work stays linear in the repeats."""
    value = "Ann Ann Ann Ann"
    text = " ".join(["Ann"] * 30)
    kept = EntitiesSchema(entities=[EntitySchema(value=value, label="first_name", start_position=0, end_position=15)])
    tracemalloc.start()
    try:
        added = repeat_spans(text, kept, [value], {normalized(value): "first_name"})
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert len(added) == 26
    assert peak < 5_000_000
