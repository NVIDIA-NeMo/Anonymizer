# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``protect`` called directly: a Session takes a decision only from a target whose output is available, at
``protect``'s return. A target that depends on a slot another target decided emits the same decision again. Inside a
caller's deferred block the Session takes them at the block's end, and not at all when the block raises."""

from __future__ import annotations

import json
import threading

import pytest

import anonymizer.graph as graph
from tests.graph.test_session import SLOT, changes, check, fold, prepared, rejection

ALICE = (graph.SubjectKey("subject-alice"), "first_name", "alice")
BOB = (graph.SubjectKey("subject-bob"), "first_name", "bob")
HELD = "9"  # the target text whose rendering fails


def _decisions(text: str) -> tuple[graph.Decision, ...]:
    """The withheld target decides Alice and Bob; every other target uses Alice's assignment and says so."""
    alice = graph.Decision(ALICE, "Carol")
    return (alice, graph.Decision(BOB, "Drew")) if text == HELD else (alice,)


def _stored(session: graph.Session) -> dict[tuple[str, str], str]:
    slots = json.loads(session.snapshot().to_bytes())["slots"]
    return {(s["subject"], s["value"]): s["assignment"] for s in slots}


def _render(text: str) -> str:
    if text == HELD:
        raise RuntimeError("scripted rendering failure")
    return text


def _run(texts: tuple[str, ...], session: graph.Session) -> graph.ProtectionResult:
    decide = graph.Operation(
        "decide",
        lambda text: {"text": text, "decisions": _decisions(text)},
        (graph.TEXT,),
        (graph.TEXT, graph.DECISIONS),
    )
    steps = (decide, graph.Operation("render", _render, (graph.TEXT,), (graph.TEXT,)))
    return graph.protect(prepared(*steps, texts=texts, session=session), session=session)


@pytest.mark.parametrize("texts", [(HELD, "1"), ("1", HELD)], ids=["withheld-first", "released-first"])
def test_a_slot_a_released_target_uses_is_kept_and_a_withheld_targets_own_is_not(texts: tuple[str, ...]) -> None:
    session = graph.Session(stable_replacements=True)
    result = _run(texts, session)
    assert [result.outcome(t).available for t in result.targets] == [text != HELD for text in texts]
    assert _stored(session) == {("subject-alice", "alice"): "Carol"}
    assert result.session_changes == changes(1)


def test_two_released_targets_using_one_new_slot_count_one_accepted() -> None:
    session = graph.Session(stable_replacements=True)
    result = _run(("1", "2"), session)
    assert result.session_changes == changes(1)
    assert _run(("1", "2"), session).session_changes == changes(0, 1)


def test_a_call_that_releases_no_target_keeps_nothing() -> None:
    session = graph.Session(stable_replacements=True)
    result = _run((HELD,), session)
    assert _stored(session) == {}
    assert session.revision == 0
    assert result.session_changes == changes()


def _fold_once(session: graph.Session) -> graph.ProtectionResult:
    return graph.protect(prepared(fold(), session=session), session=session)


def test_a_deferred_block_publishes_at_its_end_and_shows_the_earlier_session_until_then() -> None:
    session = graph.Session(stable_replacements=True)
    before = session.snapshot().to_bytes()
    with session._deferred():
        first = _fold_once(session)
        assert first.session_changes == changes(1)
        assert (session.snapshot().to_bytes(), session.revision, session.size) == (before, 0, 0)
        # A second invocation in the block reads what the first staged.
        second = _fold_once(session)
        assert second.session_changes == changes(0, 1)
        assert [r.value(r.targets[0]) for r in (first, second)] == ["Name1 wrote this."] * 2
    assert session.snapshot()._slots[0][0] == SLOT
    assert (session.revision, session.size) == (1, 1)


def test_a_deferred_block_that_raises_leaves_the_session_unchanged_and_usable() -> None:
    session = graph.Session(stable_replacements=True)
    before = session.snapshot().to_bytes()
    with pytest.raises(RuntimeError), session._deferred():
        _fold_once(session)
        raise RuntimeError("after protect returned")
    assert (session.snapshot().to_bytes(), session.revision) == (before, 0)
    assert _fold_once(session).session_changes == changes(1)
    assert session.revision == 1


def test_a_second_deferred_block_on_one_session_is_busy() -> None:
    session = graph.Session(stable_replacements=True)
    with session._deferred():
        assert rejection(lambda: session._deferred().__enter__()) == "session_busy"
    with session._deferred():  # the first block's end frees the Session
        pass


def test_protect_from_another_thread_is_busy_while_a_deferred_block_is_open() -> None:
    session = graph.Session(stable_replacements=True)
    seen: list[str] = []
    with session._deferred():
        _fold_once(session)
        other = threading.Thread(target=lambda: seen.append(rejection(lambda: _fold_once(session))))
        other.start()
        other.join()
        taken = session.snapshot()  # a snapshot from the block's own thread still shows the earlier Session
    assert seen == ["session_busy"]
    assert taken._slots == ()
    assert (session.revision, session.size) == (1, 1)


def test_a_group_withheld_for_one_members_check_keeps_the_decisions_of_its_available_outputs() -> None:
    """Pinned as built, pending a ruling on the criterion: a group withheld because one member failed a required
    check protects nothing, but each member's output is still available to the caller, so its decisions are kept."""
    session = graph.Session(stable_replacements=True)
    scope = graph.GraphScope()
    targets = tuple(scope.datum(text) for text in ("Alice wrote this.", "Signed. bad"))
    grouped = graph.ProtectionGraph(scope, targets, groups=(graph.OutputGroup(targets),))
    steps = (fold(), check(satisfied=lambda text: "bad" not in text))
    workflow = graph.Workflow("w", steps, requires=("c",))
    result = graph.protect(graph.prepare(grouped, workflow, session=session), session=session)
    assert [(o.protected, o.available) for o in result.outcomes] == [(False, True), (False, True)]
    assert result.protected == {}
    assert [result.value(t) for t in targets] == ["Name1 wrote this.", "Signed. bad"]
    assert session.snapshot()._slots[0][1].assignment == "Name1"
    assert result.session_changes == changes(1)
