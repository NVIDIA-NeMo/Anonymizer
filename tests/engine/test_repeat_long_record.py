# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Over a long generated record, the admitted spans plus the repeat step's spans, collapsed to the outer ones, are
exactly the record's expected spans: every mention of an admitted value at word edges, nothing inside a longer word
or number, nothing on a lower-case common word, and a straddling repeat as one union span."""

from __future__ import annotations

import time

from anonymizer.engine.detection.ledger import build_ledger
from anonymizer.engine.detection.repeat_spans import repeat_spans
from anonymizer.engine.schemas import EntitiesSchema, EntitySchema
from tests.long_record import LongRecord, build


def _outer_spans(record: LongRecord) -> dict[tuple[int, int], str]:
    """The admitted spans and the repeat step's spans, keeping those no longer span contains."""
    kept = [
        EntitySchema(value=a.value, label=a.label or "", start_position=a.start, end_position=a.end)
        for a in record.admitted
    ]
    added = repeat_spans(record.text, EntitiesSchema(entities=kept), build_ledger(kept, []))
    assert all(record.text[a.start_position : a.end_position] == a.value for a in added)
    spans: dict[tuple[int, int], str] = {}
    for e in kept + added:
        spans.setdefault((e.start_position, e.end_position), e.label)
    by_start = sorted(spans, key=lambda s: (s[0], -s[1]))
    outer: dict[tuple[int, int], str] = {}
    reach = -1
    for start, end in by_start:
        if end <= reach:
            continue
        outer[(start, end)] = spans[(start, end)]
        reach = end
    return outer


def _assert_exact(record: LongRecord) -> None:
    got = _outer_spans(record)
    assert record.union is not None
    want = {(e.start, e.end): e.label for e in record.expected}
    want[(record.union.start, record.union.end)] = record.union.label
    # Spelling variants depend on exact or folded matching; they are neither required nor forbidden here.
    unsettled = set(record.variants)
    got_spans = set(got) - unsettled
    assert sorted(set(want) - got_spans) == []
    assert sorted(got_spans - set(want)) == []
    # A value admitted under two labels: its spans are required, the label written on them is not settled.
    two_labels = set(record.two_labels)
    wrong_labels = [(s, got[s], label) for s, label in want.items() if s not in two_labels and got[s] != label]
    assert wrong_labels == []
    spanned_negatives = [n for n in record.negatives if any(s < n.end and n.start < e for s, e in got)]
    assert spanned_negatives == []


def test_repeat_step_spans_exactly_the_expected_mentions_of_a_long_record() -> None:
    record = build(chars=25000, seed=7)
    assert len(record.text) > 25000 and len(record.expected) > 300
    _assert_exact(record)


def test_repeat_step_stays_exact_and_fast_on_a_200k_character_record() -> None:
    record = build(chars=200000, seed=11)
    assert len(record.text) > 200000 and len(record.expected) > 2500
    began = time.perf_counter()
    _outer_spans(record)
    elapsed = time.perf_counter() - began
    assert elapsed < 20.0, f"repeat step took {elapsed:.1f}s on {len(record.text)} characters"
    _assert_exact(record)
