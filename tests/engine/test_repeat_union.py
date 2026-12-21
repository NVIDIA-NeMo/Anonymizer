# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A built-in repeat that straddles a kept or an earlier added span gets one span over their union (its cover),
labelled with the label of the cover's longest original part, ties broken by the smaller label key."""

from __future__ import annotations

import itertools
import random
import tracemalloc

import pytest

import anonymizer.engine.detection.repeat_spans as module
from anonymizer.engine.detection.repeat_spans import repeat_spans
from anonymizer.engine.schemas import EntitiesSchema, EntitySchema
from anonymizer.engine.spans import Span, Spans, relation
from anonymizer.engine.value_matching import MatchMode, count_values, entity_spans, matcher, plain_outside
from anonymizer.folds import value_key
from tests.detector_results import repeat_ledger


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
    added = repeat_spans(text, kept, repeat_ledger(labels))
    assert all(a.source == "repeat" and text[a.start_position : a.end_position] == a.value for a in added)
    return [(a.value, a.label) for a in added]


def _outermost(text: str, kept: EntitiesSchema, labels: dict[str, str]) -> list[tuple[str, str]]:
    """The added spans no other added span contains: what the detect step's collapse keeps."""
    added = repeat_spans(text, kept, repeat_ledger(labels))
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
    added = repeat_spans(_STRADDLE_CHAIN, kept, repeat_ledger(_STRADDLE_CHAIN_LABELS))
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
        added = repeat_spans(text, kept, repeat_ledger({value: "first_name"}))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert len(added) == 26
    assert peak < 5_000_000


def test_a_row_with_no_missed_repeat_compares_no_spans(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    real = module.relation
    monkeypatch.setattr(module, "relation", lambda a, b: calls.append(1) or real(a, b))
    words = [f"Name{i}" for i in range(200)]
    text = " ".join(words)
    entities, at = [], 0
    for word in words:
        entities.append(EntitySchema(value=word, label="first_name", start_position=at, end_position=at + len(word)))
        at += len(word) + 1
    assert (
        repeat_spans(text, EntitiesSchema(entities=entities), repeat_ledger(dict.fromkeys(words, "first_name"))) == []
    )
    assert calls == []


def _reference_repeat_spans(
    text: str, kept: EntitiesSchema, values: list[str], labels: dict[str, str]
) -> list[tuple[str, str, int, int]]:
    """The repeat step before the sorted lookups: every pair of originals, and every taken span per cover."""
    distinct = [v for v in dict.fromkeys(values) if v]
    spans = entity_spans(text, kept.entities)
    detected = Spans(span for span, _ in spans if span is not None)
    taken = [span for span, _ in spans if span is not None]
    originals = [(span.start, span.end, label) for span, label in spans if span is not None]
    found = []
    for leftover in count_values(text, spans, "", distinct, mode=MatchMode.EXACT):
        found.extend((u.start, u.end, leftover.value) for u in leftover.undetected_spans)
    for value in distinct:
        if not matcher(MatchMode.EXACT).judges(value):
            found.extend((u.start, u.end, value) for u in plain_outside(value, text, detected))
    occurrences = [(s, e, labels[value_key(v)]) for s, e, v in sorted(set(found)) if labels.get(value_key(v))]
    parts = originals + occurrences
    groups = [{i} for i in range(len(parts))]
    for i, j in itertools.combinations(range(len(parts)), 2):
        if relation(Span(*parts[i][:2]), Span(*parts[j][:2])).straddling and groups[i] is not groups[j]:
            merged = groups[i] | groups[j]
            for k in merged:
                groups[k] = merged
    members: dict[tuple[int, int], list] = {}
    for group in {id(g): g for g in groups}.values():
        if len(group) > 1:
            extent = (min(parts[k][0] for k in group), max(parts[k][1] for k in group))
            members.setdefault(extent, []).extend(parts[k] for k in group)
    for group in {id(g): g for g in groups}.values():
        (k,) = group if len(group) == 1 else (None,)
        if k is not None and parts[k][:2] in members:
            members[parts[k][:2]].append(parts[k])
    cover_labels = {x: min(g, key=lambda p: (p[0] - p[1], p[2]))[2] for x, g in members.items()}
    added: list[tuple[str, str, int, int]] = []
    for start, end, label in occurrences:
        cover = Span(start, end)
        while hit := [t for t in taken if relation(cover, t).straddling]:
            cover = Span(min(cover.start, *(t.start for t in hit)), max(cover.end, *(t.end for t in hit)))
        taken.append(cover)
        if (cover.start, cover.end) not in cover_labels:
            cover = Span(start, end)
        extent = (cover.start, cover.end)
        added.append((text[cover.start : cover.end], cover_labels.get(extent, label), *extent))
    return added


@pytest.mark.parametrize("seed", range(200))
def test_the_sorted_lookups_match_the_brute_force_step(seed: int) -> None:
    """Random text of a few short words, with nested, straddling and repeated kept spans."""
    rng = random.Random(seed)
    words = [rng.choice(["Ann", "Bo", "Ann Bo", "Cy", "x"]) for _ in range(rng.randint(3, 30))]
    text = " ".join(words)
    entities = []
    for _ in range(rng.randint(1, 8)):
        start = rng.randint(0, len(text) - 1)
        end = min(len(text), start + rng.randint(1, 12))
        entities.append(
            EntitySchema(value=text[start:end], label=rng.choice("ab"), start_position=start, end_position=end)
        )
    kept = EntitiesSchema(entities=entities)
    values = [e.value for e in entities] + rng.sample(["Ann", "Bo", "Ann Bo", "Cy"], 2)
    labels = {value_key(v): rng.choice("abc") for v in values}
    ledger = repeat_ledger({v: labels[value_key(v)] for v in values})
    got = [(a.value, a.label, a.start_position, a.end_position) for a in repeat_spans(text, kept, ledger)]
    assert got == _reference_repeat_spans(text, kept, values, labels)


@pytest.mark.parametrize("seed", range(300))
def test_crossing_lookup_matches_brute_force(seed: int) -> None:
    rng = random.Random(seed)
    spans = []
    for _ in range(rng.randint(0, 25)):
        start = rng.randint(0, 40)
        spans.append(Span(start, start + rng.randint(1, 12)))
    index = Spans(spans)
    for _ in range(20):
        start = rng.randint(0, 45)
        probe = Span(start, start + rng.randint(1, 15))
        assert sorted(set(index.crossing(probe)), key=lambda s: (s.start, s.end)) == [
            s for s in index if relation(probe, s).straddling
        ]


def test_an_injected_policy_that_refuses_one_occurrence_drops_exactly_that_span() -> None:
    text = "Ana Lee met Bo. Ana Lee left. Bo and Ana Lee stayed, then Bo went."
    kept = _kept(text, ("Ana Lee", "full_name", 0), ("Bo", "first_name", 0))
    ledger = repeat_ledger({"Ana Lee": "full_name", "Bo": "first_name"})
    every = repeat_spans(text, kept, ledger)
    refused = Span(every[1].start_position, every[1].end_position)
    fewer = repeat_spans(text, kept, ledger, lambda entry, at: at != refused)
    assert len(every) == 4
    assert fewer == every[:1] + every[2:]
