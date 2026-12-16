# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The repeat ledger: one entry per ``value_key``, its kept occurrences in position order, the label its repeats
are written with (the first kept span's by position), and the spread policy ``spreads``."""

from __future__ import annotations

import dataclasses
import random
import unicodedata

import pytest

from anonymizer.engine.detection.ledger import LedgerEntry, Occurrence, build_ledger, spreads
from anonymizer.engine.detection.repeat_spans import repeat_spans
from anonymizer.engine.schemas import EntitiesSchema, EntitySchema
from anonymizer.engine.spans import Span
from anonymizer.folds import value_key


def _at(text: str, value: str, label: str, nth: int = 0) -> EntitySchema:
    at = -1
    for _ in range(nth + 1):
        at = text.index(value, at + 1)
    return EntitySchema(value=value, label=label, start_position=at, end_position=at + len(value))


def _kept_ledger(text: str, *spans: tuple[str, str, int]) -> tuple[list[EntitySchema], dict[str, LedgerEntry]]:
    kept = [_at(text, value, label, nth) for value, label, nth in spans]
    return kept, build_ledger(kept, [])


NFD_LE = unicodedata.normalize("NFD", "Lê")

# (first spelling, its label, second spelling, its label, same entry?, the label of the second spelling's entry).
# Each row: two kept spans in text order; the second spelling's repeat is written with the last column's label.
_KEY_TABLE = [
    pytest.param("ALICE", "last_name", "Alice", "first_name", True, "last_name", id="case"),
    pytest.param("STRAUSS", "city", "Strauß", "last_name", True, "city", id="sharp-s"),
    pytest.param("Mary Jane", "first_name", "Mary\nJane", "full_name", True, "first_name", id="whitespace"),
    pytest.param("Mary Jane", "first_name", "Mary Jane", "full_name", True, "first_name", id="nbsp"),
    pytest.param("José", "last_name", "Jose", "first_name", False, "first_name", id="accent"),
    pytest.param("Lê", "last_name", NFD_LE, "first_name", False, "first_name", id="nfc-nfd"),
    pytest.param("Alice", "last_name", "Ａlice", "first_name", False, "first_name", id="fullwidth"),
    pytest.param("Alice", "last_name", "Ali​ce", "first_name", False, "first_name", id="zero-width-space"),
    pytest.param("Alice", "last_name", "Ali­ce", "first_name", False, "first_name", id="soft-hyphen"),
    pytest.param(
        "مُحَمَّد",
        "last_name",
        "محمد",
        "first_name",
        False,
        "first_name",
        id="arabic-points",
    ),
    pytest.param("ज़रा", "last_name", "जरा", "first_name", False, "first_name", id="nukta"),  # fmt: skip
    pytest.param("บ้าน", "last_name", "บาน", "first_name", False, "first_name", id="thai-tone-mark"),  # fmt: skip
]


@pytest.mark.parametrize(("first", "first_label", "second", "second_label", "merged", "written"), _KEY_TABLE)
def test_the_key_table(
    first: str, first_label: str, second: str, second_label: str, merged: bool, written: str
) -> None:
    """Spellings share an entry, and so a written label, exactly when their ``value_key`` is equal."""
    text = f"{first} met {second}. Later {second} left."
    kept = [_at(text, first, first_label), _at(text, second, second_label)]
    ledger = build_ledger(kept, [])
    assert (len(ledger) == 1) is merged
    assert ledger[value_key(second)].label == written
    added = repeat_spans(text, EntitiesSchema(entities=kept), ledger)
    assert [(a.start_position, a.label) for a in added] == [(text.rindex(second), written)]


def test_the_entry_holds_its_spellings_occurrences_and_labels() -> None:
    text = "ALICE met Bo. Alice left. alice stayed."
    kept, ledger = _kept_ledger(text, ("Alice", "first_name", 0), ("ALICE", "last_name", 0))
    (entry,) = ledger.values()
    assert entry.key == "alice"
    assert entry.spellings == ("ALICE", "Alice")
    assert [(o.span, o.spelling, o.label) for o in entry.occurrences] == [
        (Span(0, 5), "ALICE", "last_name"),
        (Span(14, 19), "Alice", "first_name"),
    ]
    assert entry.labels == ("last_name", "first_name")
    assert entry.label == entry.labels[0] == "last_name"


def test_an_occurrence_carries_its_kept_span() -> None:
    entity = EntitySchema(value="Ana", label="first_name", start_position=4, end_position=7, score=0.9, source="x")
    (entry,) = build_ledger([entity], []).values()
    assert entry.occurrences == (
        Occurrence(span=Span(4, 7), spelling="Ana", label="first_name", source="x", decision="kept", score=None),
    )


@pytest.mark.parametrize("seed", range(20))
def test_the_ledger_does_not_depend_on_input_order(seed: int) -> None:
    text = "Paris met PARIS in Paris. Ana and Ana Lee and ana."
    kept = [
        _at(text, "Paris", "city", 1),
        _at(text, "Paris", "first_name", 0),
        _at(text, "PARIS", "organization", 0),
        _at(text, "Ana", "first_name", 0),
        _at(text, "Ana", "last_name", 0),
        _at(text, "Ana Lee", "full_name", 0),
    ]
    listed = [("ana", ["person"]), ("Lee", ["last_name"])]
    shuffled = kept[:]
    random.Random(seed).shuffle(shuffled)
    assert build_ledger(shuffled, listed) == build_ledger(kept, listed)


@pytest.mark.parametrize("order", ["first_name first", "city first"])
def test_paris_writes_the_first_label_by_position(order: str) -> None:
    text = "Paris met Paris in Paris."
    spans = [("Paris", "first_name", 0), ("Paris", "city", 2)]
    _, ledger = _kept_ledger(text, *(spans if order == "first_name first" else spans[::-1]))
    assert ledger["paris"].label == "first_name"


def test_two_labels_write_the_first_by_position_not_the_most_mentioned() -> None:
    text = "Lindqvist, Lindqvist, Lindqvist and Lindqvist."
    _, ledger = _kept_ledger(
        text,
        ("Lindqvist", "last_name", 3),
        ("Lindqvist", "first_name", 0),
        ("Lindqvist", "last_name", 1),
        ("Lindqvist", "last_name", 2),
    )
    assert ledger["lindqvist"].label == "first_name"
    assert ledger["lindqvist"].labels == ("first_name", "last_name")


def test_a_listed_only_entry_falls_back_to_its_first_non_empty_listed_label() -> None:
    ledger = build_ledger([], [("Paris", ["", "city", "first_name"]), ("PARIS", ["organization"])])
    (entry,) = ledger.values()
    assert entry.occurrences == ()
    assert entry.labels == ()
    assert entry.label == "city"
    assert entry.spellings == ("Paris", "PARIS")


def test_a_listed_label_is_not_a_mention() -> None:
    text = "Paris met Paris."
    kept = [_at(text, "Paris", "city")]
    (entry,) = build_ledger(kept, [("Paris", ["city", "first_name"])]).values()
    assert entry.labels == ("city",)
    assert entry.label == "city"


def test_an_empty_label_is_skipped() -> None:
    text = "Ana met Ana."
    (entry,) = build_ledger([_at(text, "Ana", ""), _at(text, "Ana", "first_name", 1)], []).values()
    assert entry.labels == ("first_name",)
    assert entry.label == "first_name"
    assert [o.label for o in entry.occurrences] == ["", "first_name"]


def test_with_no_label_at_all_the_entry_does_not_spread() -> None:
    text = "Ana met Ana."
    (entry,) = build_ledger([_at(text, "Ana", "")], [("Ana", [""])]).values()
    assert entry.label is None
    assert entry.labels == ()
    assert not spreads(entry, Span(8, 11))
    assert repeat_spans(text, EntitiesSchema(entities=[_at(text, "Ana", "")]), {entry.key: entry}) == []


def test_a_released_occurrence_does_not_spread_at_exactly_its_offsets() -> None:
    text = "Alice Lee met Alice."
    (entry,) = build_ledger([_at(text, "Alice", "first_name")], []).values()
    released = Occurrence(span=Span(14, 19), spelling="Alice", label="first_name", source="detector",
                          decision="released")  # fmt: skip
    entry = dataclasses.replace(entry, occurrences=(*entry.occurrences, released))
    assert not spreads(entry, Span(14, 19))
    assert spreads(entry, Span(13, 20))  # contains the released span
    assert spreads(entry, Span(15, 18))  # lies inside it
    assert spreads(entry, Span(0, 5))


def test_repeat_spans_skips_a_released_occurrence_at_exactly_its_offsets() -> None:
    text = "Alice Lee met Alice, and Alice."
    kept = [_at(text, "Alice", "first_name")]
    (entry,) = build_ledger(kept, []).values()
    assert entry.released == frozenset()
    released = Occurrence(span=Span(14, 19), spelling="Alice", label="first_name", source="detector",
                          decision="released")  # fmt: skip
    entry = dataclasses.replace(entry, occurrences=(*entry.occurrences, released))
    assert entry.released == frozenset({Span(14, 19)})
    added = repeat_spans(text, EntitiesSchema(entities=kept), {entry.key: entry})
    assert [(e.start_position, e.end_position, e.label) for e in added] == [(25, 30, "first_name")]


def test_many_kept_and_missed_copies_of_one_value_all_spread() -> None:
    unit = "Mr. Alvarez said yes. "
    text = unit * 400
    kept = [_at_offset(unit, i) for i in range(0, 400, 2)]
    added = repeat_spans(text, EntitiesSchema(entities=kept), build_ledger(kept, []))
    assert [(e.start_position, e.end_position, e.label) for e in added] == [
        (i * len(unit) + 4, i * len(unit) + 11, "last_name") for i in range(1, 400, 2)
    ]


def _at_offset(unit: str, i: int) -> EntitySchema:
    start = i * len(unit) + 4
    return EntitySchema(value="Alvarez", label="last_name", start_position=start, end_position=start + 7)


def test_the_written_label_is_the_first_label_whenever_there_are_labels() -> None:
    rng = random.Random(5)
    text = " ".join(rng.choice(["Ana", "ANA", "Bo", "bo", "Cy"]) for _ in range(60))
    words = [(m, i) for i, m in enumerate(text.split(" "))]
    starts = [sum(len(w) + 1 for w, _ in words[:i]) for i in range(len(words))]
    for _ in range(30):
        picks = rng.sample(range(len(words)), 8)
        kept = [
            EntitySchema(
                value=words[i][0],
                label=rng.choice(["", "a", "B", "b"]),
                start_position=starts[i],
                end_position=starts[i] + len(words[i][0]),
            )  # fmt: skip
            for i in picks
        ]
        for entry in build_ledger(kept, []).values():
            if entry.labels:
                assert entry.label == entry.labels[0]
            else:
                assert entry.label is None
