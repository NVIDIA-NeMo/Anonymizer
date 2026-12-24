# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Substitute's host guard includes sibling claims even when a map request omits them."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from anonymizer.config.replace_strategies import Substitute
from anonymizer.engine.constants import (
    COL_ADMITTED_CANDIDATES,
    COL_AUGMENTED_CANDIDATES,
    COL_DETECTED_CLAIMS,
    COL_ENTITIES_BY_VALUE,
    COL_FINAL_ENTITIES,
    COL_RECONCILED_CANDIDATES,
    COL_REPLACED_TEXT,
    COL_TEXT,
    COL_VALIDATION_CANDIDATES,
)
from anonymizer.engine.graph_core.session import Session
from anonymizer.engine.ndd.model_loader import load_default_model_selection
from tests.engine.test_dropped_record_restricts import _workflow
from tests.engine.test_inner_identifier_refusal import REPLIES, _Backend
from tests.engine.test_substitute_record_route import CONFIGS, _frame

ACCOUNT = ("ZX9917", "account_number")
ADDRESS = ("Apt ZX9917", "street_address")
SIBLING = ("QR3344", [("QR3344", "account_number")])


def _run(frame: pd.DataFrame, stable: bool) -> tuple[list[str], _Backend]:
    backend = _Backend(REPLIES)
    original = frame.copy(deep=True)
    result = _workflow(backend).run(
        frame,
        replace_method=Substitute(),
        session=Session(stable_replacements=True) if stable else None,
        model_configs=CONFIGS,
        selected_models=load_default_model_selection().replace,
    )
    pd.testing.assert_frame_equal(original, frame)
    assert not result.failed_records
    return result.dataframe[COL_REPLACED_TEXT].tolist(), backend


@pytest.mark.parametrize("stable", [False, True])
@pytest.mark.parametrize("shape", ["complete", "absent", "null", "empty", "partial", "nested", "same_span"])
def test_standalone_uses_accepted_spans_and_protects_all_claims(shape: str, stable: bool) -> None:
    frame = _frame((ACCOUNT[0], [ACCOUNT]), SIBLING)
    offered = [ACCOUNT[0]]
    expected = "AB0001"
    if shape == "absent":
        frame = frame.drop(columns=COL_ENTITIES_BY_VALUE)
    elif shape == "null":
        frame.at[0, COL_ENTITIES_BY_VALUE] = None
    elif shape == "empty":
        frame.at[0, COL_ENTITIES_BY_VALUE] = {"entities_by_value": []}
    elif shape in ("partial", "nested", "same_span"):
        if shape == "nested":
            frame = _frame((ADDRESS[0], [ADDRESS, (*ACCOUNT, 4)]), SIBLING)
            offered = [ADDRESS[0]]
            expected = "Unit 4410"
        elif shape == "partial":
            frame = _frame(("Apt ZX9917 ZX9917", [ADDRESS, ACCOUNT]), SIBLING)
            offered = [ADDRESS[0], ACCOUNT[0]]
            expected = "Unit 4410 AB0001"
        else:
            frame = _frame((ACCOUNT[0], [(ACCOUNT[0], "city"), (*ACCOUNT, 0)]), SIBLING)
        first = frame.at[0, COL_FINAL_ENTITIES]["entities"][0]
        view = {"entities_by_value": [{"value": first["value"], "labels": [first["label"]]}]}
        frame.at[0, COL_ENTITIES_BY_VALUE] = json.dumps(view)
    frame.index = [7, 7]
    (a, b), backend = _run(frame, stable)
    assert a == expected
    assert b.startswith("[SUBSTITUTE_ACCOUNT_NUMBER")
    assert backend.offered[0] == [offered, [SIBLING[0]]]


@pytest.mark.parametrize("stable", [False, True])
@pytest.mark.parametrize("evidence", ["discarded", "incomplete", "validator_rejected", "private"])
def test_standalone_discarded_candidates_only_restrict(evidence: str, stable: bool) -> None:
    frame = _frame((ADDRESS[0], [ADDRESS]), SIBLING)
    inner = {
        "value": ACCOUNT[0],
        "label": ACCOUNT[1],
        "start_position": 4,
        "end_position": 10,
        "source_text_ref": {"record_id": "r0", "field_id": COL_TEXT},
        "lineage": [{"detection_result_id": "d", "observation_id": "inner"}],
        "has_fallback_protection": True,
    }
    frame[COL_VALIDATION_CANDIDATES] = [{"candidates": [inner]}, None]
    admitted = [inner] if evidence in ("discarded", "incomplete") else []
    frame[COL_ADMITTED_CANDIDATES] = [{"candidates": admitted}, None]
    frame[COL_AUGMENTED_CANDIDATES] = [{"candidates": []}, None]
    if evidence != "incomplete":
        frame[COL_RECONCILED_CANDIDATES] = [{"candidates": []}, None]
    if evidence == "private":
        claim = {"discarded": [{"value": ACCOUNT[0], "labels": [ACCOUNT[1]]}]}
        frame[COL_DETECTED_CLAIMS] = [json.dumps(claim), None]
    (a, b), backend = _run(frame, stable)
    assert a == "Unit 4410"
    if evidence in ("discarded", "private"):
        assert b.startswith("[SUBSTITUTE_ACCOUNT_NUMBER")
    else:
        assert b == ACCOUNT[0]
    assert backend.offered[0] == [[ADDRESS[0]], [SIBLING[0]]]


@pytest.mark.parametrize("stable", [False, True])
def test_one_guard_index_through_planning_and_verification(monkeypatch: pytest.MonkeyPatch, stable: bool) -> None:
    from collections.abc import Iterable

    from anonymizer.engine.value_matching import FoldedValues

    built = []
    constructor = FoldedValues.__init__

    def track(self: FoldedValues, values: Iterable[str]) -> None:
        constructor(self, values)
        built.append(self.values)

    monkeypatch.setattr(FoldedValues, "__init__", track)
    _run(_frame((ACCOUNT[0], [ACCOUNT]), SIBLING), stable)
    assert built == [(ACCOUNT[0], SIBLING[0])]


def test_projection_keeps_source_order_and_separates_missing_from_dropped() -> None:
    from anonymizer.engine.detection.detect_step import DetectionClaims
    from anonymizer.engine.errors import AnonymizerWorkflowError
    from anonymizer.engine.graph_core.authoring import GraphScope
    from anonymizer.engine.replace.route import DroppedRow, _project_guard

    frame = _frame(SIBLING, (ACCOUNT[0], [ACCOUNT]))
    frame.index = [1, 1]
    scope = GraphScope()
    targets = tuple(scope.datum(t) for t in (ACCOUNT[0], "dropped", "missing", SIBLING[0], "preview"))
    dropped = [DroppedRow(1, "dropped", DetectionClaims(unlabelled=("XK7345",)), malformed=True)]
    guard = _project_guard(frame, [3, 0], [True, False], dropped, targets, 4)
    assert guard.identifiers.values == (ACCOUNT[0], "XK7345", SIBLING[0])
    assert guard.absent and guard.absent.outside("missing")
    assert not guard.absent.outside("dropped")
    assert not guard.absent.outside("preview")
    assert guard.revision is not _project_guard(frame, [3, 0], [True, True], dropped, targets).revision
    for positions in ([3, 3], [3, 1], [3, 5], [3]):
        with pytest.raises(AnonymizerWorkflowError):
            _project_guard(frame, positions, [True, False], dropped, targets)


@pytest.mark.parametrize("stable", [False, True])
@pytest.mark.parametrize("integrated", [False, True])
@pytest.mark.parametrize("covered", [False, True])
@pytest.mark.parametrize("short_first", [False, True])
def test_same_start_surnames_preserve_all_composed_names(
    stable: bool, integrated: bool, covered: bool, short_first: bool
) -> None:
    from anonymizer.engine.constants import RECORD_ID_COLUMN
    from anonymizer.engine.detection.result import DetectionFrame

    name = "Mina Orr"
    surnames = [("Orr", "last_name", 5), ("O", "last_name", 5)]
    if short_first:
        surnames.reverse()
    spans = [("Mina", "first_name", 0), *surnames]
    if covered:
        spans.insert(0, (name, "city", 0))
    frame = _frame((name, spans), SIBLING)
    offered = [(name, "city")] if covered else [("Mina", "first_name"), ("Orr", "last_name")]
    frame.at[0, COL_ENTITIES_BY_VALUE] = {
        "entities_by_value": [{"value": v, "labels": [label]} for v, label in offered]
    }
    backend = _Backend({SIBLING[0]: name, name: "Newport", "Mina": "Nora", "Orr": "Frost"})
    runner = _workflow(backend)
    session = Session(stable_replacements=True) if stable else None
    models = load_default_model_selection().replace
    if integrated:
        result = runner.run_with_detection(
            frame[[COL_TEXT, RECORD_ID_COLUMN]],
            detect=lambda _: DetectionFrame(frame, [], (0, 1)),
            replace_method=Substitute(),
            session=session,
            model_configs=CONFIGS,
            selected_models=models,
        )
    else:
        result = runner.run(
            frame,
            replace_method=Substitute(),
            session=session,
            model_configs=CONFIGS,
            selected_models=models,
        )
    assert not result.failed_records
    a, b = result.dataframe[COL_REPLACED_TEXT]
    assert a == ("Newport" if covered else "Nora Frost")
    assert b.startswith("[SUBSTITUTE_ACCOUNT_NUMBER")
    assert backend.offered[0] == [[value for value, _ in offered], [SIBLING[0]]]


def test_composition_requires_sound_spans_in_the_same_claim_group() -> None:
    from anonymizer.engine.replace.route import _project_guard

    frame = _frame(("Mina Orr", [("Mina", "first_name"), ("Orr", "last_name")]))
    first, last = frame.at[0, COL_FINAL_ENTITIES]["entities"]
    frame[COL_DETECTED_CLAIMS] = [{"entities": [last]}]
    frame.at[0, COL_FINAL_ENTITIES] = {"entities": [first, {**last, "value": "Eve"}]}
    assert not _project_guard(frame, [0], [True], []).identifiers
    frame.at[0, COL_FINAL_ENTITIES] = {"entities": [first, last, {**last, "value": "O", "end_position": 6}]}
    assert _project_guard(frame, [0], [True], []).identifiers.values == ("Mina Orr", "Mina O")
