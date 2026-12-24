# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The normalization used by Rewrite and Substitute survives removal of the compatibility cells."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest

from anonymizer.engine.constants import (
    COL_ADMITTED_CANDIDATES,
    COL_AUGMENTED_CANDIDATES,
    COL_DETECTED_CLAIMS,
    COL_ENTITIES_BY_VALUE,
    COL_FINAL_ENTITIES,
    COL_LATENT_ENTITIES,
    COL_RECONCILED_CANDIDATES,
    COL_TEXT,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection import detect_step as step
from anonymizer.engine.detection.detect_step import DETECTION_EVIDENCE
from anonymizer.engine.detection.result import DetectionFrame
from anonymizer.engine.graph_core.authoring import GraphScope, ProtectionGraph, Workflow
from anonymizer.engine.graph_core.execution import prepare, protect
from anonymizer.engine.protection_policy import RepeatHandling
from anonymizer.engine.rewrite.rewrite_workflow import _split_detection, routes_to_rewrite
from tests.engine.test_detect_normalization import LATENT

TEXT = "Alice Smith"
INNER = {"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5}
OUTER = {"value": TEXT, "label": "full_name", "start_position": 0, "end_position": 11}
LISTED = [{"value": "Alice", "labels": ["first_name"]}, {"value": TEXT, "labels": ["full_name"]}]
BAD = {"value": "Account", "label": None, "start_position": "?"}


@pytest.mark.parametrize("encoded", [True, False])
@pytest.mark.parametrize("mode", [RepeatHandling.FAIL, RepeatHandling.RELEASE])
def test_effective_membership_and_partition_survive_projection_loss(encoded: bool, mode: RepeatHandling) -> None:
    def cell(value: dict[str, Any]) -> object:
        return json.dumps(value) if encoded else value

    samples = {
        "nested": ([INNER, OUTER], LISTED, None),
        "listed": ([OUTER], LISTED, None),
        "conflict": ([INNER, {**INNER, "label": "account_number"}], [], None),
        "absent": ([], [{"value": "Missing", "labels": ["city"]}], None),
        "empty": ([], [], None),
        "latent": ([], [], LATENT),
        "bad_latent_entry": ([], [], {"latent_entities": [None]}),
        "bad_listed_entry": ([], [None], None),
        "partial": ([OUTER, BAD], [], None),
    }
    ids = [*samples, "missing"]
    source = pd.DataFrame({COL_TEXT: [TEXT] * len(ids), RECORD_ID_COLUMN: ids})
    scope = GraphScope()
    targets = tuple(scope.datum(TEXT) for _ in ids)
    state = step.DetectState()

    def detect(frame: pd.DataFrame) -> DetectionFrame:
        out = frame.iloc[:-1].copy()
        out[COL_FINAL_ENTITIES] = [cell({"entities": spans}) for spans, _, _ in samples.values()]
        out[COL_ENTITIES_BY_VALUE] = [cell({"entities_by_value": pairs}) for _, pairs, _ in samples.values()]
        out[COL_LATENT_ENTITIES] = [cell(raw) if raw else None for _, _, raw in samples.values()]
        return DetectionFrame(out.iloc[::-1].reset_index(drop=True), [])

    op = step.detect_step(source, detect, state, repeats=mode)
    result = protect(prepare(ProtectionGraph(scope, targets), Workflow("test", (op,))))
    detected = state.detection
    assert detected.positions == tuple(reversed(range(len(samples))))
    assert result.outcome(targets[-1]).reason == "missing_output"
    assert detected.row(targets[-2]).malformed
    assert result.value(targets[0], DETECTION_EVIDENCE) == result.value(targets[1], DETECTION_EVIDENCE)
    frame = detected.frame.dataframe
    keep = {t for t in targets if result.outcome(t).terminal == "success"}
    expected = [routes_to_rewrite(v, l) for v, l in zip(frame[COL_ENTITIES_BY_VALUE], frame[COL_LATENT_ENTITIES])]
    frame.drop(
        columns=[COL_FINAL_ENTITIES, COL_ENTITIES_BY_VALUE, COL_LATENT_ENTITIES, COL_DETECTED_CLAIMS], inplace=True
    )
    nested, listed, conflict = (detected.row(t) for t in targets[:3])
    assert nested.claims.listed == listed.claims.listed == (("Alice", ("first_name",)), (TEXT, ("full_name",)))
    assert [e.value for e in nested.claims.spans] == ["Alice", TEXT]
    assert [e.value for e in listed.claims.spans] == [TEXT]
    assert not nested.claims.reconciled and not nested.claims.discarded
    assert nested.covered == {0} and not listed.covered
    assert listed.effective == ((TEXT, ("full_name",)),)
    rewrite = mode is RepeatHandling.RELEASE
    assert nested.effective == listed.effective + ((("Alice", ("first_name",)),) if rewrite else ())
    assert conflict.effective == (("Alice", ("first_name", "account_number") if rewrite else ("first_name",)),)
    assert detected.row(targets[3]).effective == (("Missing", ("city",)),)
    routed, passed = _split_detection(detected, keep)
    assert routed[RECORD_ID_COLUMN].tolist() == [
        r.record_id for r, t, m in zip(detected.rows, detected.owners, expected) if m and t in keep
    ]
    assert passed[RECORD_ID_COLUMN].tolist() == ["empty"]


def test_discarded_claim_keeps_both_origins_and_no_edit_authority() -> None:
    def candidate(span: dict[str, Any], origin: str) -> dict[str, Any]:
        return {
            **span,
            "source_text_ref": {"record_id": "a", "field_id": COL_TEXT},
            "lineage": [{"detection_result_id": "d", "observation_id": origin}],
            "has_fallback_protection": True,
        }

    frame = pd.DataFrame(
        {
            COL_FINAL_ENTITIES: [{"entities": [OUTER]}],
            COL_ADMITTED_CANDIDATES: [{"candidates": [candidate(OUTER, "outer"), candidate(INNER, "first")]}],
            COL_AUGMENTED_CANDIDATES: [{"candidates": [candidate(INNER, "second")]}],
            COL_RECONCILED_CANDIDATES: [{"candidates": [candidate(OUTER, "outer")]}],
        }
    )
    scope = GraphScope()
    (row,) = step.normalize_rows(frame, [scope.datum(TEXT)], [step.RecordId("a")], RepeatHandling.FAIL)
    assert row.effective == ((TEXT, ("full_name",)),)
    assert row.claims.reconciled[0].lineage[0].observation_id == "outer"
    assert [ref.observation_id for ref in row.claims.discarded[0].lineage] == ["first", "second"]
    assert row.claims.as_cell()["discarded"] == LISTED[:1]
    assert (
        step.DetectionClaims.from_claim_cell(json.dumps(row.claims.as_cell())).discarded_pairs
        == row.claims.discarded_pairs
    )

    # A malformed display column cannot erase evidence from the admitted candidates.
    frame[COL_FINAL_ENTITIES] = ["unreadable"]
    (dropped,) = step.dropped_row_claims(frame)
    assert dropped.spans == ()
    assert dropped.listed == ((TEXT, ("full_name",)),)
    assert dropped.discarded == row.claims.discarded
    assert dropped.discarded_pairs == (("Alice", ("first_name",)),)


def test_salvage_never_creates_span_or_merges_missing_with_empty() -> None:
    frame = pd.DataFrame({COL_FINAL_ENTITIES: [{"entities": [OUTER, BAD]}, "unreadable"]})
    partial, empty = step.dropped_row_claims(frame)
    assert not partial.spans and not empty.spans
    assert partial.listed == ((TEXT, ("full_name",)),) and partial.unlabelled == ("Account",)
    assert not empty.listed and not empty.unlabelled
    assert step.dropped_claims(frame) == [partial.as_cell(), empty.as_cell()]
    assert step.DetectionClaims.from_claim_cell(json.dumps(partial.as_cell())) == partial


def test_pre_detected_spans_and_private_claims_keep_independent_order() -> None:
    original = step.DetectionClaims.from_cells(
        json.dumps({"entities": [OUTER, INNER]}), {"entities_by_value": LISTED[:1]}
    )
    assert [span.value for span in original.spans] == [TEXT, "Alice"]
    assert original.listed == (("Alice", ("first_name",)),)
    separate = step.DetectionClaims.from_claim_cell(
        json.dumps(
            {
                "entities": [INNER],
                "entities_by_value": LISTED[1:],
                "discarded": LISTED[:1],
                "unlabelled": [{"value": "Account"}],
            }
        )
    )
    assert [span.value for span in separate.spans] == ["Alice"]
    assert separate.listed == ((TEXT, ("full_name",)),)
    assert separate.discarded_pairs == original.listed
    assert not separate.discarded and separate.unlabelled == ("Account",)


def test_supplied_empty_value_routes_without_becoming_a_claim() -> None:
    row = step.normalize_row(
        GraphScope().datum(TEXT), step.RecordId("a"), {}, {"entities_by_value": [{}]}, None, RepeatHandling.RELEASE
    )
    assert row.routes_to_rewrite and row.effective == (("", ()),)
    assert not row.claims.listed and not row.reported


@pytest.mark.parametrize("rewrite", [True, False])
def test_detection_stage_preserves_source_identity_before_effects(rewrite: bool) -> None:
    from anonymizer.engine.errors import InvalidInputError

    scope = GraphScope()
    left, right = scope.datum("same"), scope.datum("same")
    graph = ProtectionGraph(scope, (left, right))
    frame = pd.DataFrame({COL_TEXT: ["same", "same"], RECORD_ID_COLUMN: ["a", "b"]})
    calls = []

    def detect(data: pd.DataFrame) -> DetectionFrame:
        calls.append(len(data))
        found = data.iloc[::-1].copy()
        found[COL_FINAL_ENTITIES] = [[], []]
        return DetectionFrame(found, [], (1, 0))

    mode = RepeatHandling.RELEASE if rewrite else RepeatHandling.FAIL
    with pytest.raises(InvalidInputError):
        step.DetectionStage.bind(frame.iloc[:1], detect, graph, repeats=mode, rewrite=rewrite)
    stage = step.DetectionStage.bind(frame, detect, graph, repeats=mode, rewrite=rewrite)
    assert stage.graph is graph
    assert not calls
    protect(prepare(stage.graph, Workflow("observe", (stage.operation,))))
    assert calls == [2]
    assert stage.state.detection.owners == (right, left)
    assert [row.record_id for row in stage.state.detection.rows] == ["b", "a"]
