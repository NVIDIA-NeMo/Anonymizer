# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The detect step publishes each target's detection evidence beside its mentions."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import pandas as pd

from anonymizer.engine.constants import (
    COL_AUGMENTED_ENTITIES,
    COL_ENTITIES_BY_VALUE,
    COL_FINAL_ENTITIES,
    COL_TEXT,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.augmentation import parse_response, place_proposals
from anonymizer.engine.detection.detect_step import (
    DETECTION_EVIDENCE,
    DetectionEvidence,
    DetectState,
    EvidenceStatus,
    UnlocatedCount,
    detect_step,
    with_unlocated_advisory,
)
from anonymizer.engine.detection.result import (
    DetectedSpan,
    DetectionFrame,
    DetectorResult,
    DetectorRow,
    render_detector_result,
)
from anonymizer.engine.graph_core.authoring import (
    GraphScope,
    Mention,
    Operation,
    ProtectionGraph,
    Workflow,
)
from anonymizer.engine.graph_core.execution import ProtectionResult, prepare, protect
from anonymizer.engine.graph_core.ports import MENTIONS, TEXT
from anonymizer.engine.schemas import AugmenterResponse, EffectiveLabelPolicy, SourceTextRef, SourceView

TEXTS = ("Alice met Bob in Paris.", "Carol left Rome.", "Nothing here.")


def _e(text: str, value: str, label: str) -> dict[str, Any]:
    start = text.index(value)
    return {"value": value, "label": label, "start_position": start, "end_position": start + len(value)}


def _source(texts: tuple[str, ...] = TEXTS) -> pd.DataFrame:
    return pd.DataFrame({COL_TEXT: list(texts), RECORD_ID_COLUMN: [f"r{i}" for i in range(len(texts))]})


def _run(
    detect: Callable[[pd.DataFrame], DetectionFrame], texts: tuple[str, ...] = TEXTS
) -> tuple[ProtectionResult, tuple, list[tuple[Any, Any]]]:
    """``detect`` through the detect step and a consumer that reads both outputs; returns what the consumer saw."""
    source = _source(texts)
    scope = GraphScope()
    targets = tuple(scope.datum(t) for t in source[COL_TEXT])
    seen: list[tuple[Any, Any]] = []

    def consume(text: str, mentions: tuple, evidence: DetectionEvidence) -> str:
        seen.append((mentions, evidence))
        return text

    consumer = Operation("consume", consume, (TEXT, MENTIONS, DETECTION_EVIDENCE), (TEXT,))
    step = detect_step(source, detect, DetectState())
    result = protect(prepare(ProtectionGraph(scope, targets), Workflow("w", (step, consumer))))
    return result, targets, seen


def _frame(rows: list[dict[str, Any]], positions: tuple[int, ...] | None = None) -> Callable:
    def detect(df: pd.DataFrame) -> DetectionFrame:
        at = positions if positions is not None else tuple(range(len(rows)))
        out = df.iloc[list(at)].reset_index(drop=True)
        out[COL_FINAL_ENTITIES] = [r["entities"] for r in rows]
        out[COL_ENTITIES_BY_VALUE] = [r.get("by_value") for r in rows]
        return DetectionFrame(out, [], at)

    return detect


def _evidence(r: ProtectionResult, targets: tuple) -> list[DetectionEvidence | None]:
    return [r.value(t, DETECTION_EVIDENCE) for t in targets]


ROWS = [
    {"entities": {"entities": [_e(TEXTS[0], "Alice", "first_name"), _e(TEXTS[0], "Paris", "city")]}},
    {"entities": {"entities": [_e(TEXTS[1], "Carol", "first_name")]}},
    {"entities": {"entities": []}},
]


def test_scripted_builtin_and_custom_publish_same_evidence() -> None:
    builtin, targets, _ = _run(_frame(ROWS))
    custom_rows = tuple(
        DetectorRow(
            f"r{i}",
            spans=tuple(
                DetectedSpan(e["start_position"], e["end_position"], e["label"], e["value"])
                for e in row["entities"]["entities"]
            ),
        )
        for i, row in enumerate(ROWS)
    )
    custom, custom_targets, _ = _run(lambda df: render_detector_result(df, DetectorResult(rows=custom_rows)))
    assert _evidence(builtin, targets) == _evidence(custom, custom_targets)
    assert [e.status for e in _evidence(builtin, targets) if e] == [
        EvidenceStatus.ANSWERED,
        EvidenceStatus.ANSWERED,
        EvidenceStatus.ANSWERED_EMPTY,
    ]


def test_reordered_rows_attach_to_own_target() -> None:
    by_value = {"entities_by_value": [{"value": "Bob", "labels": ["first_name"]}]}
    rows = [ROWS[1], {**ROWS[0], "by_value": by_value}]
    r, targets, _ = _run(_frame(rows, positions=(1, 0)))
    first, second, third = _evidence(r, targets)
    assert first is not None and first.reported == (("Bob", ("first_name",)),)
    assert second is not None and second.reported == ()
    assert third is None


def _custom(*rows: DetectorRow) -> Callable[[pd.DataFrame], DetectionFrame]:
    return lambda df: render_detector_result(df, DetectorResult(rows=rows))


def test_reported_value_absent_from_text_is_answered() -> None:
    r, targets, _ = _run(_custom(DetectorRow("r0", extra_values=(("Bob", "first_name"),))), texts=("Alice",))
    assert r.value(targets[0], DETECTION_EVIDENCE) == DetectionEvidence(
        reported=(("Bob", ("first_name",)),), status=EvidenceStatus.ANSWERED
    )


def test_reported_value_in_text_is_answered() -> None:
    r, targets, _ = _run(_custom(DetectorRow("r0", extra_values=(("Alice", "first_name"),))), texts=("Alice",))
    assert r.value(targets[0], DETECTION_EVIDENCE) == DetectionEvidence(
        reported=(("Alice", ("first_name",)),), status=EvidenceStatus.ANSWERED
    )


def test_missing_required_evidence_is_not_empty_success() -> None:
    r, targets, seen = _run(_frame(ROWS[:2], positions=(0, 1)))
    assert r.outcome(targets[2]).terminal != "success"
    assert r.value(targets[2], DETECTION_EVIDENCE) is None
    assert len(seen) == 2


def test_kept_spans_agree_reported_values_differ() -> None:
    text = TEXTS[0]
    spans = {"entities": [_e(text, "Alice", "first_name")]}
    rows = [
        {"entities": spans, "by_value": {"entities_by_value": [{"value": "Bob", "labels": ["first_name"]}]}},
        {"entities": {"entities": []}},
        {"entities": {"entities": []}},
    ]
    other = [{**rows[0], "by_value": {"entities_by_value": [{"value": "Paris", "labels": ["city"]}]}}, *rows[1:]]
    a, ta, _ = _run(_frame(rows))
    b, tb, _ = _run(_frame(other))
    assert r_mentions(a, ta[0]) == r_mentions(b, tb[0])
    assert _evidence(a, ta)[0] != _evidence(b, tb)[0]


def r_mentions(r: ProtectionResult, target: Any) -> list[tuple[int, int, str]]:
    return [(m.span.start, m.span.end, m.label) for m in r.value(target, MENTIONS) or ()]


def _holds_mention(value: object) -> bool:
    if isinstance(value, Mention):
        return True
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return any(_holds_mention(getattr(value, f.name)) for f in dataclasses.fields(value))
    if isinstance(value, (tuple, list, set, frozenset)):
        return any(_holds_mention(v) for v in value)
    if isinstance(value, dict):
        return any(_holds_mention(v) for v in value.values())
    return False


def test_every_accepted_interval_grounded_in_own_target() -> None:
    r, targets, seen = _run(_frame(ROWS))
    for target in targets:
        for m in r.value(target, MENTIONS) or ():
            assert m.datum is target
            assert target.text[m.span.start : m.span.end] == m.text
    assert not any(_holds_mention(evidence) for _, evidence in seen)


def test_after_review_rebinding_a_reader_of_both_outputs_sees_graph_mentions_and_mention_free_evidence() -> None:
    r, targets, seen = _run(_frame(ROWS))
    assert [len(mentions) for mentions, _ in seen] == [2, 1, 0]
    for (mentions, evidence), target in zip(seen, targets):
        assert all(m.datum is target for m in mentions)
        assert isinstance(evidence, DetectionEvidence)
        assert not _holds_mention(evidence)


# --- The unlocated flag (spec L13) -------------------------------------------------------------------------------------

_PLACED = {
    "entities": [
        {"value": "Alice", "label": "first_name", "placement": "located", "tier": "exact", "occurrences": 1},
        {"value": "Zed", "label": "first_name", "placement": "unlocated"},
        {"value": "Q-7", "label": "account_id", "placement": "unlocated"},
        {"value": "Bob", "label": "first_name", "placement": "known"},
    ],
    "items": 4,
}


def _with_augmented(rows: list[dict[str, Any]], cells: list[object]) -> Callable:
    base = _frame(rows)

    def detect(df: pd.DataFrame) -> DetectionFrame:
        result = base(df)
        result.dataframe[COL_AUGMENTED_ENTITIES] = cells
        return dataclasses.replace(result, labels=("first_name", "account_id"))

    return detect


def test_unlocated_pairs_make_the_evidence_incomplete_with_a_value_free_count() -> None:
    r, targets, _ = _run(_with_augmented(ROWS, [_PLACED, None, {"entities": [], "items": 0}]))
    first, second, third = _evidence(r, targets)
    assert first is not None and first.status is EvidenceStatus.INCOMPLETE
    assert first.unlocated == UnlocatedCount(2, ("first_name", "account_id"))
    assert "Zed" not in first.unlocated.cause and "Q-7" not in first.unlocated.cause
    assert second is not None and (second.status, second.unlocated) == (EvidenceStatus.ANSWERED, None)
    assert third is not None and (third.status, third.unlocated) == (EvidenceStatus.ANSWERED_EMPTY, None)


def test_the_unlocated_advisory_exists_only_for_a_row_with_a_count() -> None:
    state = DetectState()
    source = _source()
    scope = GraphScope()
    targets = tuple(scope.datum(t) for t in source[COL_TEXT])
    result = protect(
        prepare(
            ProtectionGraph(scope, targets),
            Workflow("w", (detect_step(source, _with_augmented(ROWS, [_PLACED, None, None]), state),)),
        )
    )
    flagged, clean, _ = (with_unlocated_advisory(result.outcome(t), state.detection.row(t)) for t in targets)
    assert [(a.check, a.status, a.cause) for a in flagged.advisories] == [
        ("augmenter_unlocated", "failed", "2 augmenter value(s) not found in the text; labels: first_name, account_id")
    ]
    assert clean.advisories == () and flagged.qualification == clean.qualification


def _placed_cell(text: str, entities: list[dict[str, str]]) -> dict[str, Any]:
    """A permissive-mode reply parsed and placed in ``text``, as the augmenter writes its trace cell."""
    view = SourceView(
        source_text_ref=SourceTextRef(record_id="r", field_id="text"), start_position=0, end_position=len(text)
    )
    reply = AugmenterResponse.model_validate({"entities": entities})
    parsed = parse_response(reply, policy=EffectiveLabelPolicy.from_labels(allowed_labels=None, excluded_labels=[]))
    placed = place_proposals(canonical_text=text, source_view=view, parsed=parsed, seed_values=())
    return placed.grounded_entities.model_dump(mode="json")


def test_the_cause_names_only_configured_labels_in_their_configured_spelling() -> None:
    """A label the model invented (permissive mode) is counted as "other", never written into the cause."""
    cell = _placed_cell(
        "Call Anna today",
        [{"value": "Zoltan", "label": "Zoltan_Kovacs"}, {"value": "Bob", "label": "FIRST NAME"}],
    )
    count = UnlocatedCount.of(cell, ("first_name", "city"))
    assert count is not None
    assert count.cause == "1 augmenter value(s) not found in the text; labels: none configured; 1 other"
    assert "zoltan" not in count.cause.casefold() and "Bob" not in count.cause

    both = _placed_cell(
        "Call Anna today", [{"value": "Zoltan", "label": "Zoltan_Kovacs"}, {"value": "Ed", "label": "first_name"}]
    )
    count = UnlocatedCount.of(both, ("First_Name", "city"))
    assert count is not None
    assert count.cause == "2 augmenter value(s) not found in the text; labels: First_Name; 1 other"
    for label in count.labels:
        assert label in ("First_Name", "city")
