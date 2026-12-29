# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A Session keeps assignments across ``protect`` calls; without one, ``protect`` behaves as before."""

from __future__ import annotations

import contextvars
import copy
import dataclasses
import json
import pickle
import subprocess
import sys
import weakref
from collections.abc import Callable
from typing import Any

import pytest

import anonymizer.graph as graph
from anonymizer.engine.graph_core.execution import _Projection
from anonymizer.engine.graph_core.session import (
    BY_VALUE,
    FALLBACK,
    CompositionDecision,
    SessionChanges,
    SubstituteDecision,
)

ORIGINAL = "Alice"
SLOT = (graph.SubjectKey("subject-alice"), "first_name", "alice")
DONE = graph.register_kind("test-session-done", bool, lambda v: v is True)


def changes(*counts: int) -> SessionChanges:
    return SessionChanges(*counts)


def fold(calls: list[str] | None = None, prefix: str = "Name") -> graph.Operation:
    """A toy phase-scoped fold: mints ``{prefix}{n}`` from a per-call counter unless the Session view has one."""

    def run(text: tuple[str, ...], session: tuple[graph.SessionView, ...]) -> list[dict[str, Any]]:
        if calls is not None:
            calls.append("fold")
        minted = iter(range(1, 1_000))
        out = []
        for t, view in zip(text, session):
            if ORIGINAL not in t:
                out.append({"text": t, "decisions": ()})
                continue
            value = view.lookup(SLOT) or f"{prefix}{next(minted)}"
            out.append({"text": t.replace(ORIGINAL, value), "decisions": (graph.Decision(SLOT, value),)})
        return out

    return graph.Operation.phase_scoped("fold", run, (graph.TEXT, graph.SESSION), (graph.TEXT, graph.DECISIONS))


def emit(per_target: Callable[[int], tuple[graph.Decision, ...]], name: str = "emit") -> graph.Operation:
    """A per-target operation emitting ``per_target(index)`` decisions, the index being the target's text."""
    return graph.Operation(
        name,
        lambda text: {"text": text, "decisions": per_target(int(text))},
        (graph.TEXT,),
        (graph.TEXT, graph.DECISIONS),
    )


def check(name: str = "v", satisfied: Callable[[str], bool] = lambda t: True, foreign: bool = False) -> Any:
    def check(text: str, assess: graph.Assessor) -> graph.Assessment:
        return graph.Assessment(satisfied(text)) if foreign else assess(satisfied(text))

    return graph.Operation.verifier(name, check, (graph.TEXT,), checks=("c",), subject=(graph.TEXT,))


def build(*texts: str) -> tuple[graph.ProtectionGraph, tuple[graph.Datum, ...]]:
    scope = graph.GraphScope()
    targets = tuple(scope.datum(t) for t in texts)
    return graph.ProtectionGraph(scope, targets), targets


def prepared(*steps: Any, texts: tuple[str, ...] = ("Alice wrote this.",), **kw: Any) -> Any:
    g, _ = build(*texts)
    requires = ("c",) if any(s.checks for s in steps) else ()
    return graph.prepare(g, graph.Workflow("w", steps, requires=requires), **kw)


def rejection(fn: Callable[[], Any]) -> str:
    with pytest.raises(graph.GraphRejection) as info:
        fn()
    return info.value.code


def test_session_mode_table() -> None:
    off, stable = graph.Session(), graph.Session(stable_replacements=True)
    assert prepared(fold(), session=off).session_mode == graph.SessionMode()
    assert prepared(fold(), session=stable).session_mode == graph.SessionMode(stable_replacements=True)
    assert rejection(lambda: graph.Session(identity_matching=True)) == "session_mode_invalid"
    assert rejection(lambda: graph.Session(stable_replacements=1)) == "session_mode_invalid"  # ty: ignore[invalid-argument-type]
    on_on = graph.Session(stable_replacements=True, identity_matching=True)
    assert rejection(lambda: prepared(fold(), session=on_on)) == "session_mode_unsupported"
    assert rejection(lambda: prepared(fold(), session="stable")) == "not_a_session"


def test_bare_session_is_off_off() -> None:
    assert graph.Session().mode == graph.SessionMode()


def test_stable_session_reuses_an_assignment_across_protect_calls() -> None:
    session = graph.Session(stable_replacements=True)
    p = prepared(fold(), session=session)
    first = graph.protect(p, session=session)
    assert (first.session_changes, session.revision) == (changes(1, 0, 0, 0), 1)
    second = graph.protect(prepared(fold(), session=session), session=session)
    assert (second.session_changes, session.revision) == (changes(0, 1, 0, 0), 1)
    assert [t for _, t in first.content()] == [t for _, t in second.content()] == ["Name1 wrote this."]


def test_off_off_session_retains_nothing() -> None:
    session = graph.Session()
    p = prepared(fold(prefix="A"), session=session)
    assert graph.protect(p, session=session).session_changes == changes()
    p2 = prepared(fold(prefix="B"), session=session)
    result = graph.protect(p2, session=session)
    assert [t for _, t in result.content()] == ["B1 wrote this."]
    assert (result.session_changes, session.revision) == (changes(), 0)


def test_no_session_equals_an_explicit_off_off_session() -> None:
    seen: list[str | None] = []

    def read(text: str, session: graph.SessionView) -> str:
        seen.append(session.lookup(SLOT))
        return text.replace(ORIGINAL, "[NAME]")

    reader = graph.Operation("read", read, (graph.TEXT, graph.SESSION))
    p = prepared(reader, check(satisfied=lambda t: ORIGINAL not in t), texts=("Alice", "Bob"))
    bare, explicit = graph.protect(p), graph.protect(p, session=graph.Session())
    assert bare.content() == explicit.content()
    assert bare.outcomes == explicit.outcomes
    assert bare.ledger() == explicit.ledger()
    assert bare.session_changes == explicit.session_changes == changes()
    assert seen == [None] * 4


def test_stable_session_without_decisions_output_is_rejected_before_callbacks() -> None:
    calls: list[str] = []
    op = graph.Operation("t", lambda text: calls.append("t") or text)
    session = graph.Session(stable_replacements=True)
    assert rejection(lambda: prepared(op, session=session)) == "session_without_resolution"
    assert calls == []


def test_mode_mismatch_is_rejected_before_callbacks() -> None:
    calls: list[str] = []
    stable = graph.Session(stable_replacements=True)
    p_stable = prepared(fold(calls), session=stable)
    assert rejection(lambda: graph.protect(p_stable)) == "session_mismatch"
    assert rejection(lambda: graph.protect(prepared(fold(calls)), session=stable)) == "session_mismatch"
    assert rejection(lambda: graph.protect(p_stable, session=object())) == "not_a_session"  # ty: ignore[invalid-argument-type]
    assert calls == []


def test_prepared_value_holds_no_live_session() -> None:
    session = graph.Session(stable_replacements=True)
    p = prepared(fold(), session=session)
    assert not any(isinstance(getattr(p, f.name), graph.Session) for f in dataclasses.fields(p))
    with pytest.raises(TypeError):
        pickle.dumps(p)


def test_second_protect_and_snapshot_are_busy_during_execution() -> None:
    session = graph.Session(stable_replacements=True)
    other = prepared(fold(), session=session)
    codes: list[str] = []

    def nested(text: str) -> str:
        for attempt in (lambda: graph.protect(other, session=session), session.snapshot):
            try:
                attempt()
            except graph.GraphRejection as exc:
                codes.append(exc.code)
        return text

    outer = prepared(graph.Operation("nested", nested), fold(), session=session)
    assert graph.protect(outer, session=session).outcomes[0].terminal == "success"
    assert codes == ["session_busy", "session_busy"]
    assert graph.protect(other, session=session).session_changes == changes(0, 1, 0, 0)
    assert session.snapshot().revision == 1


_CHILD = """
import sys
import anonymizer.graph as g
s = g.Session.restore(g.SessionSnapshot.from_bytes(sys.stdin.buffer.read()))
v = s._view().lookup((g.SubjectKey("subject-alice"), "first_name", "alice"))
print(s.mode.stable_replacements, s.revision, v)
"""


def test_snapshot_round_trips_through_bytes_in_another_process() -> None:
    session = graph.Session(stable_replacements=True)
    graph.protect(prepared(fold(), session=session), session=session)
    data = session.snapshot().to_bytes()
    out = subprocess.run([sys.executable, "-I", "-c", _CHILD], input=data, capture_output=True, check=True).stdout
    assert out.decode().split() == ["True", "1", "Name1"]
    restored = graph.Session.restore(graph.SessionSnapshot.from_bytes(data))
    graph.protect(prepared(emit(lambda i: (graph.Decision(SLOT, "X", True),)), texts=("0",), session=restored),
                  session=restored)  # fmt: skip
    assert (restored.revision, session.revision) == (2, 1)
    assert graph.SessionSnapshot.from_bytes(data) == session.snapshot()


def test_incompatible_snapshot_is_rejected() -> None:
    session = graph.Session(stable_replacements=True)
    graph.protect(prepared(fold(), session=session), session=session)
    good = json.loads(session.snapshot().to_bytes())
    (entry,) = good["slots"]
    variants = [
        {**good, "version": 1},
        {**good, "version": 3},
        {**good, "key_policy": "unknown"},
        {**good, "table_version": "obsolete"},
        {**good, "format": "other"},
        {**good, "mode": {**good["mode"], "normalization": "unknown-v9"}},
        # The value key before the dotless ı was folded: its slots are keyed otherwise, so it does not load.
        {**good, "mode": {**good["mode"], "normalization": "casefold-whitespace-v1"}},
        {**good, "mode": {**good["mode"], "stable_replacements": False, "identity_matching": True}},
        {**good, "mode": {**good["mode"], "normalization": []}},
        {**good, "slots": [{"subject": ""}]},
        {**good, "slots": [{**entry, "revision": 2}]},
    ]
    for doc in variants:
        assert rejection(lambda: graph.SessionSnapshot.from_bytes(json.dumps(doc).encode())) == "snapshot_incompatible"
    for garbage in (b"\xff\x00", b"not json", b"[]", "text", b"[" * 200_000):
        assert rejection(lambda: graph.SessionSnapshot.from_bytes(garbage)) == "snapshot_incompatible"  # ty: ignore[invalid-argument-type]
    assert rejection(lambda: graph.Session.restore(b"{}")) == "snapshot_incompatible"  # ty: ignore[invalid-argument-type]


def test_dotless_i_snapshot_restores_one_key_and_rejects_the_previous_normalization() -> None:
    session = graph.Session(stable_replacements=True)
    slot = (BY_VALUE, "first_name", "işik")
    graph.protect(prepared(emit(lambda i: (graph.Decision(slot, "Ayla"),)), texts=("0",), session=session),
                  session=session)  # fmt: skip
    snapshot = session.snapshot()
    restored = graph.Session.restore(graph.SessionSnapshot.from_bytes(snapshot.to_bytes()))
    assert restored.mode.normalization == "casefold-dotless-i-whitespace-v2"
    assert restored.size == 1
    assert restored._view().lookup(slot) == "Ayla"
    assert restored._view().is_original("Işık")
    assert restored._view().is_original("IŞIK")

    legacy_mode = dataclasses.replace(snapshot.mode, normalization="casefold-whitespace-v1")
    legacy = dataclasses.replace(snapshot, mode=legacy_mode)
    assert rejection(lambda: graph.SessionSnapshot.from_bytes(legacy.to_bytes())) == "snapshot_incompatible"
    assert rejection(lambda: graph.Session.restore(legacy)) == "snapshot_incompatible"


def test_reprs_and_errors_show_no_values() -> None:
    session = graph.Session(stable_replacements=True)
    graph.protect(prepared(fold(prefix="Zebulon"), session=session), session=session)
    view = session._view()
    rendered = [session, session.snapshot(), view, graph.Decision(SLOT, "Zebulon1"), SLOT[0]]
    for value in rendered:
        for text in (repr(value), str(value)):
            assert "Zebulon" not in text and "alice" not in text.lower() and "subject-alice" not in text
    for value in (session, view):
        with pytest.raises(TypeError):
            pickle.dumps(value)
    for bad in (lambda: graph.SubjectKey(""), lambda: view.lookup(("Alice", "x", "y")),  # ty: ignore[invalid-argument-type]
                lambda: graph.Decision(SLOT, 5)):  # ty: ignore[invalid-argument-type]  # fmt: skip
        with pytest.raises(graph.GraphRejection) as info:
            bad()
        assert "Alice" not in str(info.value) and "5" not in str(info.value)


def test_view_membership_questions_survive_a_snapshot() -> None:
    """``assigned_elsewhere`` and ``is_original`` answer from normalized values, the same after a restore."""
    other = (graph.SubjectKey("subject-paris"), "city", "paris")
    session = graph.Session(stable_replacements=True)
    decisions = (graph.Decision(SLOT, "Zebulon1"), graph.Decision(other, "Lyon"))
    graph.protect(prepared(emit(lambda i: decisions), texts=("0",), session=session), session=session)
    restored = graph.Session.restore(graph.SessionSnapshot.from_bytes(session.snapshot().to_bytes()))
    questions = [
        ("assigned_elsewhere", "ZEBULON1", SLOT),
        ("assigned_elsewhere", " zebulon1 ", other),
        ("assigned_elsewhere", "lyon", SLOT),
        ("assigned_elsewhere", "Lyon", other),
        ("assigned_elsewhere", "Nobody", SLOT),
        ("is_original", "ALICE", None),
        ("is_original", "Paris", None),
        ("is_original", "Zebulon1", None),
    ]

    def answers(view: graph.SessionView) -> list[bool]:
        return [getattr(view, name)(*(a for a in (value, slot) if a is not None)) for name, value, slot in questions]

    expected = [False, True, True, False, False, True, True, False]
    assert answers(session._view()) == answers(restored._view()) == expected
    view = session._view()
    with pytest.raises(TypeError):
        iter(view)  # ty: ignore[no-matching-overload]
    with pytest.raises(graph.GraphRejection):
        view.assigned_elsewhere("Lyon", ("Alice", "x", "y"))  # ty: ignore[invalid-argument-type]
    assert "lyon" not in repr(view).lower() and "paris" not in repr(view).lower()


def test_view_membership_questions_check_their_input_and_normalize_slot_values() -> None:
    unnormalized = (graph.SubjectKey("subject-x"), "city", "  New   YORK ")
    session = graph.Session(stable_replacements=True)
    graph.protect(prepared(emit(lambda i: (graph.Decision(unnormalized, "Lyon"),)), texts=("0",), session=session),
                  session=session)  # fmt: skip
    view = session._view()
    assert view.is_original("new york")
    for bad in (lambda: view.is_original(5), lambda: view.assigned_elsewhere(5, SLOT)):  # ty: ignore[invalid-argument-type]
        assert rejection(bad) == "invalid_value"


def test_reserved_subject_keys_cannot_be_constructed_but_restore_from_a_snapshot() -> None:
    for name in ("by-value", "substitute-fallback"):
        assert rejection(lambda: graph.SubjectKey(name)) == "reserved_subject_key"
    session = graph.Session(stable_replacements=True)
    decisions = (
        graph.Decision((BY_VALUE, "first_name", "alice"), "Bob"),
        graph.Decision((FALLBACK, "first_name", "zed"), "zed"),
    )
    graph.protect(prepared(emit(lambda i: decisions), texts=("0",), session=session), session=session)
    data = session.snapshot().to_bytes()
    restored = graph.Session.restore(graph.SessionSnapshot.from_bytes(data))
    assert restored.snapshot().to_bytes() == data
    assert [slot[0] for slot, _ in restored.snapshot()._slots] == [BY_VALUE, FALLBACK]
    doc = json.loads(data)
    doc["slots"][1]["assignment"] = "Bob"
    assert rejection(lambda: graph.SessionSnapshot.from_bytes(json.dumps(doc).encode())) == "snapshot_incompatible"


def test_acceptance_survives_withholding_and_skips_cancel_and_inconsistency() -> None:
    withheld = graph.Session(stable_replacements=True)
    p = prepared(fold(), check(satisfied=lambda t: False), session=withheld)
    result = graph.protect(p, session=withheld)
    assert not result.outcomes[0].protected
    assert (result.session_changes, withheld.revision) == (changes(1, 0, 0, 0), 1)

    token = graph.CancelToken()
    cancelled = graph.Session(stable_replacements=True)
    stop = graph.Operation("stop", lambda text: token.cancel() or text)
    p = prepared(fold(), stop, texts=("Alice one", "Alice two"), session=cancelled)
    result = graph.protect(p, session=cancelled, cancel=token)
    assert result.outcomes[1].terminal == "cancelled"
    assert (result.session_changes, cancelled.revision) == (changes(), 0)

    foreign = graph.Session(stable_replacements=True)
    result = graph.protect(prepared(fold(), check(foreign=True), session=foreign), session=foreign)
    assert not result.consistent
    assert (result.session_changes, foreign.revision) == (changes(), 0)


def test_cancel_after_every_target_is_released_accepts_nothing() -> None:
    token = graph.CancelToken()
    session = graph.Session(stable_replacements=True)
    stop = graph.Operation.phase_scoped(
        "stop", lambda text: token.cancel() or [True] * len(text), (graph.TEXT,), (graph.OperationIO("d", DONE),)
    )
    p = prepared(fold(), check(), stop, texts=("Alice one", "Alice two"), session=session)
    result = graph.protect(p, session=session, cancel=token)
    assert result.state.cancelled
    assert all(o.protected for o in result.outcomes)
    assert (result.session_changes, session.revision) == (changes(), 0)


def test_conflicting_decisions_follow_target_order() -> None:
    session = graph.Session(stable_replacements=True)
    first = emit(lambda i: (graph.Decision(SLOT, f"V{i}"),))
    graph.protect(prepared(first, texts=("0", "1"), session=session), session=session)
    revise = emit(lambda i: (graph.Decision(SLOT, "R", supersedes=True),), name="revise")
    result = graph.protect(prepared(revise, texts=("0",), session=session), session=session)
    assert (result.session_changes, session.revision) == (changes(0, 0, 1, 0), 2)
    (entry,) = json.loads(session.snapshot().to_bytes())["slots"]
    assert (entry["assignment"], entry["revision"], entry["by"]) == ("R", 2, "revise")
    assert entry["superseded"] == [{"assignment": "V0", "revision": 1, "by": "emit"}]


def test_an_ignored_decision_is_visible_only_as_a_count() -> None:
    """A differing decision without ``supersedes`` keeps the retained value; the Session reports only a count.

    Neither the result's ``session_changes`` nor the Session or its snapshot names the slot, operation or target
    of an ignored decision; the emitted tuple stays readable only as the operation's own output.
    """
    session = graph.Session(stable_replacements=True)
    p = prepared(emit(lambda i: (graph.Decision(SLOT, f"V{i}"),)), texts=("0", "1"), session=session)
    result = graph.protect(p, session=session)
    assert result.session_changes == changes(1, 0, 0, 1)
    assert [f.name for f in dataclasses.fields(result.session_changes)] == [
        "accepted",
        "reused",
        "revised",
        "ignored",
        "fallbacks",
        "observed",
    ]
    assert b"V1" not in session.snapshot().to_bytes() and b"V0" in session.snapshot().to_bytes()
    assert "V1" not in repr(result) + repr(session) + repr(session.snapshot())
    assert result.value(result.targets[1], graph.DECISIONS) == (graph.Decision(SLOT, "V1"),)


def test_session_seed_is_about_no_candidate() -> None:
    v = graph.Operation.verifier(
        "v", lambda session, assess: assess(True), (graph.SESSION,),
        checks=("c",), subject=(graph.SESSION,),
    )  # fmt: skip
    g, _ = build("Alice")
    with pytest.raises(graph.GraphRejection) as info:
        graph.prepare(g, graph.Workflow("w", (v,), requires=("c",)))
    assert (info.value.code, info.value.detail) == ("verifier_subject_invalid", "v.session: about no candidate")


def test_a_falsy_session_subclass_is_still_used() -> None:
    class Empty(graph.Session):
        def __len__(self) -> int:
            return 0

    session = Empty(stable_replacements=True)
    assert not session
    result = graph.protect(prepared(fold(), session=session), session=session)
    assert (result.session_changes, session.revision) == (changes(1, 0, 0, 0), 1)


def test_view_is_read_only() -> None:
    views: list[graph.SessionView] = []

    def keep(text: str, session: graph.SessionView) -> str:
        views.append(session)
        return text

    graph.protect(prepared(graph.Operation("keep", keep, (graph.TEXT, graph.SESSION))))
    (view,) = views
    with pytest.raises(AttributeError):
        view.mode = graph.SessionMode(stable_replacements=True)  # ty: ignore[invalid-assignment]
    with pytest.raises(AttributeError):
        view.extra = 1  # ty: ignore[unresolved-attribute]
    with pytest.raises(TypeError):
        view._assignments[SLOT] = "X"  # ty: ignore[invalid-assignment]


def test_lock_is_released_when_an_exception_escapes_protect() -> None:
    class Escape(BaseException):
        pass

    session = graph.Session(stable_replacements=True)

    def boom(text: str) -> str:
        raise Escape

    with pytest.raises(Escape):
        graph.protect(prepared(graph.Operation("boom", boom), fold(), session=session), session=session)
    assert session.snapshot().revision == 0


def test_superseded_history_round_trips_through_bytes() -> None:
    session = graph.Session(stable_replacements=True)
    graph.protect(prepared(emit(lambda i: (graph.Decision(SLOT, "A"),)), texts=("0",), session=session),
                  session=session)  # fmt: skip
    revise = emit(lambda i: (graph.Decision(SLOT, "B", supersedes=True),), name="revise")
    graph.protect(prepared(revise, texts=("0",), session=session), session=session)
    data = session.snapshot().to_bytes()
    restored = graph.SessionSnapshot.from_bytes(data)
    assert restored == session.snapshot() and restored.to_bytes() == data
    (entry,) = json.loads(data)["slots"]
    assert entry["superseded"] == [{"assignment": "A", "revision": 1, "by": "emit"}]


def test_decisions_within_one_target_follow_operation_order() -> None:
    session = graph.Session(stable_replacements=True)
    first = emit(lambda i: (graph.Decision(SLOT, "First"),), name="first")
    second = emit(lambda i: (graph.Decision(SLOT, "Second"),), name="second")
    result = graph.protect(prepared(first, second, texts=("0",), session=session), session=session)
    assert result.session_changes == changes(1, 0, 0, 1)
    (entry,) = json.loads(session.snapshot().to_bytes())["slots"]
    assert (entry["assignment"], entry["by"]) == ("First", "first")


def test_a_supersede_in_the_same_call_takes_a_later_revision() -> None:
    session = graph.Session(stable_replacements=True)
    step = emit(lambda i: (graph.Decision(SLOT, f"V{i}", supersedes=i == 1),))
    result = graph.protect(prepared(step, texts=("0", "1"), session=session), session=session)
    assert (result.session_changes, session.revision) == (changes(1, 0, 1, 0), 2)
    (entry,) = json.loads(session.snapshot().to_bytes())["slots"]
    assert (entry["assignment"], entry["revision"]) == ("V1", 2)
    assert entry["superseded"] == [{"assignment": "V0", "revision": 1, "by": "emit"}]


def test_fallback_slots_are_counted_apart_and_left_out_of_size_and_label_counts() -> None:
    """A new fallback slot counts in ``accepted`` and in ``fallbacks``; ``size`` and ``label_counts`` skip it."""
    session = graph.Session(stable_replacements=True)
    assert session.size == 0 and session.label_counts() == {} and bool(session)
    decisions = (
        graph.Decision((BY_VALUE, "first_name", "alice"), "Bob"),
        graph.Decision((BY_VALUE, "city", "paris"), "Lyon"),
        graph.Decision((BY_VALUE, "first_name", "carol"), "Dana"),
        graph.Decision((FALLBACK, "first_name", "zed"), "zed"),
    )
    result = graph.protect(prepared(emit(lambda i: decisions), texts=("0",), session=session), session=session)
    assert result.session_changes == SessionChanges(accepted=4, fallbacks=1)
    assert session.size == 3
    assert session.label_counts() == {"city": 1, "first_name": 2}
    assert list(session.label_counts()) == ["city", "first_name"]


def test_label_counts_is_busy_during_protect_and_size_still_reads() -> None:
    session = graph.Session(stable_replacements=True)
    seen: list[Any] = []

    def during(i: int) -> tuple[graph.Decision, ...]:
        seen.append(session.size)
        seen.append(rejection(session.label_counts))
        return (graph.Decision(SLOT, "Bob"),)

    graph.protect(prepared(emit(during), texts=("0",), session=session), session=session)
    assert seen == [0, "session_busy"]


def test_a_failure_while_accepting_leaves_the_session_as_it_was(monkeypatch: pytest.MonkeyPatch) -> None:
    from anonymizer.engine.graph_core import session as session_module

    entry, made = session_module._Entry, [0]

    def failing_entry(*args: Any) -> Any:
        made[0] += 1
        if made[0] == 3:
            raise MemoryError("while accepting")
        return entry(*args)

    session = graph.Session(stable_replacements=True)
    decisions = tuple(graph.Decision((graph.SubjectKey(f"s{i}"), "first_name", f"n{i}"), f"V{i}") for i in range(5))
    scope = graph.GraphScope()
    op = graph.Operation(
        "emit",
        lambda text: {"text": text, "decisions": decisions},
        (graph.TEXT,),
        (graph.TEXT, graph.DECISIONS),
    )
    prepared_graph = graph.prepare(
        graph.ProtectionGraph(scope, (scope.datum("x"),)), graph.Workflow("w", (op,)), session=session
    )
    monkeypatch.setattr(session_module, "_Entry", failing_entry)
    with pytest.raises(MemoryError):
        graph.protect(prepared_graph, session=session)
    assert (session.size, session.revision) == (0, 0)
    graph.SessionSnapshot.from_bytes(session.snapshot().to_bytes())


_VALUE_SLOT = (BY_VALUE, "", "alice")


def _record(session: graph.Session, *decisions: graph.Decision) -> SessionChanges:
    plan = prepared(emit(lambda i: decisions), texts=("0",), session=session)
    return graph.protect(plan, session=session).session_changes


def _clone(session: graph.Session) -> graph.Session:
    data = session.snapshot().to_bytes()
    clone = graph.Session.restore(graph.SessionSnapshot.from_bytes(data))
    assert clone.snapshot().to_bytes() == data
    return clone


def test_served_labels_advance_once_without_reshaping_a_held_mask() -> None:
    session = graph.Session(stable_replacements=True)
    token = "[SUBSTITUTE_USER_NAME_1]"
    initial = SubstituteDecision(_VALUE_SLOT, token, shaping_label=" USER_NAME ", labels=("user_name",))
    assert _record(session, initial) == SessionChanges(accepted=1)
    repeat = _clone(session)
    original = session.snapshot().to_bytes()
    assert _record(repeat, dataclasses.replace(initial, observe_only=True)) == SessionChanges()
    assert repeat.snapshot().to_bytes() == original
    new = dataclasses.replace(initial, labels=(" FIRST_NAME ", "first_name"), observe_only=True)
    assert _record(session, new) == SessionChanges(observed=1)
    assert (session.size, session.revision) == (1, 2)
    assert session.snapshot().to_bytes() != original
    restored = _clone(session)
    held = restored._view().assignment(_VALUE_SLOT)
    assert held is not None
    assert (held.value, held.shaping_label, held.labels) == (token, "user_name", ("first_name", "user_name"))
    assert restored.label_counts() == {"first_name": 1, "user_name": 1}
    assert _record(restored, new) == SessionChanges()
    assert restored.snapshot() == session.snapshot()
    assert token not in repr(held) + repr(session.snapshot()) + repr(initial)


@pytest.mark.parametrize("reverse", [True, False])
def test_bound_and_unbound_retain_distinct_reservations_across_restore(reverse: bool) -> None:
    first = SubstituteDecision(_VALUE_SLOT, "Maya", shaping_label="first_name", labels=("first_name",))
    second = SubstituteDecision(SLOT, "Taylor", shaping_label="first_name", labels=("first_name",))
    if reverse:
        first, second = second, first
    session = graph.Session(stable_replacements=True)
    _record(session, first)
    session = _clone(session)
    _record(session, second, graph.Decision((FALLBACK, "first_name", "kim"), "kim"))
    view = _clone(session)._view()
    assert (view.lookup(SLOT), view.lookup(_VALUE_SLOT)) == ("Taylor", "Maya")
    assert view.assigned_to_other_value(" MAYA ", SLOT)
    assert view.assigned_to_other_value("Taylor", _VALUE_SLOT)
    assert not view.assigned_to_other_value("Maya", _VALUE_SLOT)
    assert view.assigned_to_other_value("KIM", SLOT) and not view.is_original("Kim")


def test_observed_compositions_publish_only_with_their_returned_uses() -> None:
    session = graph.Session(stable_replacements=True)
    initial = SubstituteDecision(_VALUE_SLOT, "Maya", shaping_label="first_name", labels=("first_name",))
    _record(session, initial)
    before = session.snapshot()
    observed = dataclasses.replace(
        initial, observe_only=True, labels=("user_name",), composed_originals=("  ALICE   MORENO ",)
    )
    with pytest.raises(KeyboardInterrupt), session._deferred():
        _record(session, observed)
        assert session.snapshot() == before
        assert session._view().is_original("Alice Moreno")
        raise KeyboardInterrupt
    assert session.snapshot() == before and not session._view().is_original("Alice Moreno")

    def render(text: str) -> str:
        if text == "1":
            raise RuntimeError("unavailable")
        return text

    withheld = dataclasses.replace(observed, labels=("account_number",), composed_originals=("Alice Stone",))
    decide = emit(lambda i: (observed if i == 0 else withheld,))
    rendering = graph.Operation("render", render, (graph.TEXT,), (graph.TEXT,))
    result = graph.protect(prepared(decide, rendering, texts=("1", "0"), session=session), session=session)
    assert [o.available for o in result.outcomes] == [False, True]
    clone = _clone(session)
    assert clone.label_counts() == {"first_name": 1, "user_name": 1}
    assert clone._view().is_original("Alice Moreno")
    assert not clone._view().is_original("Alice Stone")


def test_metadata_and_reservations_required_for_bytes_and_direct_restore() -> None:
    session = graph.Session(stable_replacements=True)
    first = SubstituteDecision(_VALUE_SLOT, "Maya", shaping_label="first_name", labels=("first_name",))
    second = dataclasses.replace(first, slot=SLOT, value="Taylor")
    _record(session, first, second)
    snapshot = session.snapshot()
    (slot, entry), (other, bound) = snapshot._slots
    for bad in (
        dataclasses.replace(snapshot, version=1),
        dataclasses.replace(snapshot, key_policy="obsolete"),
        dataclasses.replace(snapshot, table_version="obsolete"),
        dataclasses.replace(snapshot, _slots=((slot, entry), (slot, entry))),
        dataclasses.replace(snapshot, _slots=((slot, entry), (other, dataclasses.replace(bound, assignment=" MAYA ")))),
        *(
            dataclasses.replace(snapshot, _slots=((slot, broken),))
            for broken in (
                dataclasses.replace(entry, labels=()),
                dataclasses.replace(entry, shaping_label=""),
                dataclasses.replace(entry, kind="bound"),
                dataclasses.replace(entry, revision=snapshot.revision + 1),
                dataclasses.replace(entry, superseded=(("previous", entry.revision, "emit"),)),
            )
        ),
    ):
        assert rejection(lambda: graph.Session.restore(bad)) == "snapshot_incompatible"
        assert rejection(lambda: graph.SessionSnapshot.from_bytes(bad.to_bytes())) == "snapshot_incompatible"
    for field in ("labels", "shaping_label", "kind", "composed_originals"):
        doc = json.loads(snapshot.to_bytes())
        del doc["slots"][0][field]
        assert rejection(lambda: graph.SessionSnapshot.from_bytes(json.dumps(doc).encode())) == "snapshot_incompatible"


def test_invalid_live_reservations_are_atomic_and_generic_slots_may_still_share() -> None:
    session = graph.Session(stable_replacements=True)
    generic = graph.Decision(SLOT, "Maya")
    other = graph.Decision((graph.SubjectKey("bob"), "first_name", "bob"), "Maya")
    _record(session, generic, other)
    before = _clone(session).snapshot()
    marker = graph.Decision((FALLBACK, "first_name", "maya"), "maya")
    stock = SubstituteDecision(_VALUE_SLOT, " MAYA ", shaping_label="first_name", labels=("first_name",))
    for conflict in stock, marker, dataclasses.replace(marker, value="wrong"):
        with pytest.raises(graph.GraphRejection, match="invalid_decision"), session._deferred():
            _record(session, dataclasses.replace(other, value="Nora", supersedes=True))
            _record(session, conflict)
        assert session.snapshot() == before
    with pytest.raises(graph.GraphRejection, match="invalid_decision"):
        _record(session, dataclasses.replace(generic, value="Nora", supersedes=True), stock)
    assert session.snapshot() == before


def test_explicit_revision_preserves_stock_metadata_and_history() -> None:
    session = graph.Session(stable_replacements=True)
    stock = SubstituteDecision(
        SLOT, "Maya", shaping_label="first_name", labels=("first_name",), composed_originals=("Alice Moreno",)
    )
    _record(session, stock)
    before = session.snapshot()
    with pytest.raises(graph.GraphRejection, match="invalid_decision"):
        _record(session, graph.Decision(_VALUE_SLOT, "maya"))
    assert session.snapshot() == before
    assert _record(session, graph.Decision(SLOT, "Taylor", supersedes=True)) == SessionChanges(revised=1)
    view = _clone(session)._view()
    assert view.lookup(SLOT) == "Taylor"
    assert view.shaping_label(SLOT) == "first_name"
    assert view.is_original("alice moreno")
    assert session.snapshot()._slots[0][1].superseded == (("Maya", 1, "emit"),)


def test_copied_marker_is_not_an_assignment_and_legacy_instances_cannot_inherit_version() -> None:
    session = graph.Session(stable_replacements=True)
    _record(session, graph.Decision((FALLBACK, "first_name", "kim"), "kim"))
    snapshot = copy.deepcopy(session.snapshot())
    clone = graph.Session.restore(snapshot)
    assert clone.size == 0 and clone.label_counts() == {}
    assert clone._view().assigned_to_other_value("Kim", SLOT)
    assert clone.snapshot().to_bytes() == session.snapshot().to_bytes()
    # A Python object loaded from v1 lacks actual instance fields, even though defaults exist on the class.
    for old, attribute in ((snapshot, "version"), (snapshot._slots[0][1], "kind")):
        original = getattr(old, attribute)
        object.__delattr__(old, attribute)
        assert rejection(lambda: graph.Session.restore(snapshot)) == "snapshot_incompatible"
        assert rejection(snapshot.to_bytes) == "snapshot_incompatible"
        object.__setattr__(old, attribute, original)


@pytest.mark.parametrize("field", ["assignment", "by", "value", "label", "subject"])
def test_unpaired_surrogates_cannot_make_a_restored_snapshot_unwritable(field: str) -> None:
    session = graph.Session(stable_replacements=True)
    _record(session, graph.Decision(SLOT, "Maya"))
    doc = json.loads(session.snapshot().to_bytes())
    doc["slots"][0][field] = "\ud800"
    assert rejection(lambda: graph.SessionSnapshot.from_bytes(json.dumps(doc).encode())) == "snapshot_incompatible"


def test_generic_composition_requires_held_value_and_survives_revision_without_a_shape() -> None:
    session = graph.Session(stable_replacements=True)
    observation = CompositionDecision(SLOT, "Maya", composed_originals=(" ALICE    MORENO ",))
    assert rejection(lambda: _record(session, observation)) == "invalid_decision"
    _record(session, graph.Decision(SLOT, "Maya"))
    raw = graph.SessionView(session.mode, session.revision, {SLOT: "Maya"}).assignment(SLOT)
    assert raw is not None and raw.kind == "generic" and not raw.labels and not raw.shaping_label
    assert session._view().assignment(SLOT) == raw
    assert rejection(lambda: _record(session, dataclasses.replace(observation, value="wrong"))) == "invalid_decision"
    with pytest.raises(RuntimeError), session._deferred():
        assert _record(session, observation) == SessionChanges(observed=1)
        assert session._view().is_original("Alice Moreno")
        raise RuntimeError("after rendering")
    assert not session._view().is_original("Alice Moreno")
    assert _record(session, observation) == SessionChanges(observed=1)
    assert _record(session, observation) == SessionChanges()
    _record(session, graph.Decision(SLOT, "Taylor", supersedes=True))
    view = _clone(session)._view()
    assert view.is_original("Alice Moreno") and view.lookup(SLOT) == "Taylor"
    assert view.assignment(SLOT) == dataclasses.replace(raw, value="Taylor")
    assert session.label_counts() == {"first_name": 1}
    assert session.revision == 3


def test_generic_composition_cannot_reclassify_an_assignment() -> None:
    session = graph.Session(stable_replacements=True)
    _record(session, SubstituteDecision(SLOT, "Maya", shaping_label="first_name", labels=("first_name",)))
    observation = CompositionDecision(SLOT, "Maya", composed_originals=("Alice Moreno",))
    assert rejection(lambda: _record(session, observation)) == "invalid_decision"
    assert rejection(lambda: dataclasses.replace(observation, composed_originals=())) == "invalid_decision"
    assert rejection(lambda: dataclasses.replace(observation, supersedes=True)) == "invalid_decision"
    assert not session._view().is_original("Alice Moreno")


def test_projected_acceptance_uses_only_the_final_producer_on_returned_targets() -> None:
    session = graph.Session(stable_replacements=True)
    early = emit(lambda _: (graph.Decision(SLOT, "overwritten"),), "draft")
    final = emit(lambda i: (graph.Decision(SLOT, f"answer-{i}"),), "final")
    plan = prepared(early, final, check(), texts=("0", "1"), session=session)
    projection = _Projection(plan.graph, session)
    with session._deferred():
        with projection.collecting():
            # An independent invocation in the same context keeps ordinary graph semantics.
            other = graph.Session(stable_replacements=True)
            graph.protect(prepared(fold(), check(), session=other), session=other)
            assert other.size == 1
            result = graph.protect(plan, session=session)
        assert result.session_changes == changes()
        assert projection.accept({plan.graph.targets[1]}) == changes(1)
        assert session.size == 0
    assert session._view().lookup(SLOT) == "answer-1"


@pytest.mark.parametrize("partial", [False, True])
def test_a_narrower_projection_respects_records_groups_and_dependencies(partial: bool) -> None:
    scope = graph.GraphScope()
    a, b, c, d, e = targets = tuple(scope.datum(str(i)) for i in range(5))
    g = graph.ProtectionGraph(
        scope,
        targets,
        records=(scope.record((a, b)),),
        groups=(graph.OutputGroup((b, c)),),
        dependencies=(graph.Dependency(d, c),),
    )
    session = graph.Session(stable_replacements=True)
    workflow = graph.Workflow(
        "projection", (emit(lambda i: (graph.Decision(SLOT, f"answer-{i}"),)), check()), requires=("c",)
    )
    plan = graph.prepare(g, workflow, session=session, partial_release=partial)
    projection = _Projection(g, session)
    with projection.collecting():
        result = graph.protect(plan, session=session)
    assert projection.projected_text(set(targets)) == result.protected
    visible = {b, c, d, e}
    assert set(projection.projected_text(visible)) == (visible if partial else {e})
    assert projection.accept(visible) == (changes(1, 0, 0, 3) if partial else changes(1))
    assert session._view().lookup(SLOT) == ("answer-1" if partial else "answer-4")


@pytest.mark.parametrize("interrupt", [False, True])
def test_copied_context_releases_a_projection_when_collection_ends(interrupt: bool) -> None:
    session = graph.Session(stable_replacements=True)
    plan = prepared(fold(), check(), session=session)
    projection = _Projection(plan.graph, session)
    reference = weakref.ref(projection)
    with session._deferred():
        try:
            with projection.collecting():
                copied = contextvars.copy_context()
                assert copied.run(_Projection.collecting_for, plan.graph)
                if interrupt:
                    raise InterruptedError
                graph.protect(plan, session=session)
        except InterruptedError:
            assert interrupt
    assert not copied.run(_Projection.collecting_for, plan.graph)
    del projection
    assert reference() is None
