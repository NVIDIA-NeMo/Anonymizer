# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stable Substitute coverage and publication through the integrated graph with reversed transport."""

from __future__ import annotations

from collections.abc import Sequence
from unittest.mock import patch

import pytest

from anonymizer.engine.constants import COL_REPLACED_TEXT, COL_TEXT
from anonymizer.engine.graph_core.authoring import GraphScope, Identity, ProtectionGraph
from anonymizer.engine.graph_core.session import BY_VALUE, Decision, Session, SessionSnapshot, SessionView, SubjectKey
from anonymizer.engine.graph_core.span import Span
from anonymizer.engine.replace import occurrence_plan
from tests.engine.test_substitute_record_route import FN, Mark, _answers, _bound_run, _BoundModel, _frame

ALICE = ("Alice", [("Alice", FN)])
TOKEN = "[SUBSTITUTE_FIRST_NAME_1]"


def _restored(session: Session) -> Session:
    return Session.restore(SessionSnapshot.from_bytes(session.snapshot().to_bytes()))


def _run(session: Session, model: _BoundModel, *rows: tuple[str, Sequence[Mark]]) -> list[str]:
    scope = GraphScope()
    frame = _frame(*rows)
    graph = ProtectionGraph(scope, tuple(scope.datum(t) for t in frame[COL_TEXT]))
    result = _bound_run(frame, graph, model, session)
    assert not result.failed_records
    assert all(o.protected for o in result.outcomes or ())
    return result.dataframe[COL_REPLACED_TEXT].tolist()


def test_one_assignment_read_precedes_requests_and_a_covered_call_builds_nothing() -> None:
    session = Session(stable_replacements=True)
    cold = _BoundModel({("r0", 0): _answers("Maya")})
    assert _run(session, cold, ALICE, ALICE) == ["Maya", "Maya"]
    assert cold.asked == [("r0", 0, ["c1"])]
    before = session.snapshot().to_bytes()
    session = _restored(session)
    with (
        patch.object(SessionView, "assignment", autospec=True, side_effect=SessionView.assignment) as read,
        patch.object(occurrence_plan, "build_request", side_effect=AssertionError),
    ):
        row = ("Alice met Alice", [("Alice", FN), ("Alice", FN)])
        assert _run(session, _BoundModel({}), row, row) == ["Maya met Maya"] * 2
        assert read.call_count == 1
    assert session.snapshot().to_bytes() == before
    mixed = _BoundModel({("r0", 0): [{"id": "c2", "synthetic": "Omar"}]})
    row = ("Alice met Bob", [("Alice", FN), ("Bob", FN)])
    assert _run(session, mixed, row, row) == ["Maya met Omar"] * 2
    assert mixed.asked == [("r0", 0, ["c2"])]


@pytest.mark.parametrize("first", [True, False])
def test_unusable_held_mask_reserves_its_own_number_and_does_not_displace_a_safe_sibling(first: bool) -> None:
    session = Session(stable_replacements=True)
    assert _run(session, _BoundModel({("r0", 0): _answers("Alice")}), ALICE) == [TOKEN]
    session = _restored(session)
    conflict = (f"Alice near {TOKEN}", [("Alice", FN)])
    rows = [conflict, ALICE] if first else [ALICE, conflict]
    model = _BoundModel({("r0" if first else "r1", 0): _answers("Alice")})
    expected = [f"[SUBSTITUTE_FIRST_NAME_2] near {TOKEN}", TOKEN]
    assert _run(session, model, *rows) == (expected if first else expected[::-1])
    assert _run(_restored(session), _BoundModel({}), ALICE) == [TOKEN]


def test_one_shared_fallback_is_rechecked_for_each_conflict() -> None:
    session = Session(stable_replacements=True)
    _run(session, _BoundModel({("r0", 0): _answers("Maya")}), ALICE)
    model = _BoundModel({("r0", 0): _answers("Erin")})
    first = ("Alice near Maya", [("Alice", FN)])
    second = ("Alice near Maya and Erin", [("Alice", FN)])
    assert _run(session, model, first, second, ALICE) == ["Erin near Maya", f"{TOKEN} near Maya and Erin", "Maya"]
    assert model.asked == [("r0", 0, ["c1"])]
    assert _run(_restored(session), _BoundModel({}), ALICE) == ["Maya"]


@pytest.mark.parametrize("owner_missing", [True, False])
def test_missing_answer_fails_only_targets_depending_on_it(owner_missing: bool) -> None:
    session = Session(stable_replacements=True)
    frame = _frame(("Alice and Bob", [("Alice", FN), ("Bob", FN)]), ALICE)
    scope = GraphScope()
    graph = ProtectionGraph(scope, tuple(scope.datum(t) for t in frame[COL_TEXT]))
    supplied = "c2" if owner_missing else "c1"
    model = _BoundModel({("r0", 0): [{"id": supplied, "synthetic": "Maya"}], ("r0", 1): []})
    result = _bound_run(frame, graph, model, session)
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ([] if owner_missing else ["Maya"])
    assert len(result.failed_records) == (2 if owner_missing else 1)
    assert session.size == (0 if owner_missing else 1)
    assert model.asked == [("r0", 0, ["c1", "c2"]), ("r0", 1, ["c1" if owner_missing else "c2"])]


def test_a_held_homonym_does_not_disambiguate_the_remaining_echo() -> None:
    scope = GraphScope()
    target = scope.datum("Alice met Alice")
    frame = _frame((target.text, [("Alice", FN), ("Alice", FN)]))
    subject = SubjectKey("employee")
    session = Session(stable_replacements=True)
    slot = (subject, FN, "alice")
    session._accept([(Decision(slot, "Maya"), "seed")])
    graph = ProtectionGraph(scope, (target,), identities=(Identity(target, Span(0, 5), subject),))
    model = _BoundModel(
        {
            ("r0", 0): [{"original": "Alice", "label": FN, "synthetic": "Wrong"}],
            ("r0", 1): [{"id": "c2", "synthetic": "Erin"}],
        }
    )
    result = _bound_run(frame, graph, model, session)
    assert model.asked == [("r0", 0, ["c2"]), ("r0", 1, ["c2"])]
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Maya met Erin"]
    restored = _restored(session)
    held = restored._view().assignment(slot)
    assert held and held.kind == "generic" and held.labels == ()
    assert restored._view().lookup((BY_VALUE, "", "alice")) == "Erin"


@pytest.mark.parametrize("joined", [True, False])
def test_only_an_observed_split_name_blocks_a_later_proposal(joined: bool) -> None:
    session = Session(stable_replacements=True)
    if joined:
        _run(
            session,
            _BoundModel({("r0", 0): _answers("Maya", "Smith")}),
            ("Alice Moreno", [("Alice", FN), ("Moreno", "last_name")]),
        )
    else:
        _run(
            session,
            _BoundModel({("r0", 0): _answers("Maya"), ("r1", 0): _answers("Smith")}),
            ALICE,
            ("Moreno", [("Moreno", "last_name")]),
        )
    result = _run(_restored(session), _BoundModel({("r0", 0): _answers("Alice Moreno")}), ("Bob", [("Bob", FN)]))
    assert result == [TOKEN if joined else "Alice Moreno"]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("both_held", [False, True])
def test_local_markers_cannot_be_shared_between_labels_of_one_subject(reverse: bool, both_held: bool) -> None:
    subject = SubjectKey("employee")

    def invoke(rows: list[tuple[str, str]], model: _BoundModel, session: Session) -> list[str]:
        frame = _frame(*[(t, [("Alice", label)]) for t, label in rows])
        scope = GraphScope()
        targets = tuple(scope.datum(t) for t, _ in rows)
        graph = ProtectionGraph(scope, targets, identities=tuple(Identity(t, Span(0, 5), subject) for t in targets))
        result = _bound_run(frame, graph, model, session)
        assert all(o.protected for o in result.outcomes or ())
        return result.dataframe[COL_REPLACED_TEXT].tolist()

    session = Session(stable_replacements=True)
    seed = [("Alice", FN)]
    if both_held:
        seed.append(("Alice id", "employee_number"))
    invoke(seed, _BoundModel({("r0", 0): _answers("Maya"), ("r1", 0): _answers("Erin")}), session)
    session = _restored(session)
    rows = [("Alice near Maya", FN), ("Alice id near Erin" if both_held else "Alice id", "employee_number")]
    if reverse:
        rows.reverse()
    rows.append(("Alice", FN))
    out = invoke(rows, _BoundModel({("r0", 0): _answers("Dana"), ("r1", 0): _answers("Dana")}), session)
    assert out[0].startswith("Dana") and out[1].startswith("[SUBSTITUTE_") and out[2] == "Maya"
    assert _restored(session).snapshot().to_bytes() == session.snapshot().to_bytes()


def test_overwritten_candidate_cannot_publish_the_original_receipt() -> None:
    scope = GraphScope()
    frame = _frame(ALICE)
    graph = ProtectionGraph(scope, (scope.datum("Alice"),))
    model = _BoundModel({("r0", 0): _answers("Maya")})
    session = Session(stable_replacements=True)
    with patch("anonymizer.engine.replace.route._apply_uses", return_value="Overwritten"):
        result = _bound_run(frame, graph, model, session)
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Overwritten"]
    assert result.outcomes and result.outcomes[0].available and not result.outcomes[0].protected
    assert session.size == 0
