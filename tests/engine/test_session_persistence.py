# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a stable Session keeps after a call that released only some of its records, or that raised: a new assignment
or fallback marker is kept only when a released record's map uses it, and a call that raises leaves the Session as
it was."""

from __future__ import annotations

import contextlib
import functools
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

import anonymizer as a
from anonymizer.engine.graph_core.session import Session
from anonymizer.engine.replace import route
from anonymizer.graph import SessionSnapshot
from anonymizer.interface.anonymizer import Anonymizer
from anonymizer.interface.results import AnonymizerResult, SessionCallChanges
from tests.engine.slot_answers import SlotAnswers
from tests.engine.test_replace_session import _protect, _slots

HOLD = "HOLD"


def _withholding() -> Any:
    """A record whose text holds ``HOLD`` fails at ``replace``, after the map step decided its substitutes, and the
    call goes on without it. No stock route tolerates that failure today (it raises the call, as the last test
    shows), so the route's invocation is patched to tolerate it."""
    real, invoke = route._apply_uses, route.run_invocation

    def apply(text: str, edits: Any) -> str:
        if HOLD in text:
            raise _Rendering
        return real(text, edits)

    stack = contextlib.ExitStack()
    stack.enter_context(patch.object(route, "_apply_uses", apply))
    stack.enter_context(patch.object(route, "run_invocation", functools.partial(invoke, tolerate=(_Rendering,))))
    return stack


class _Rendering(Exception):
    """A scripted rendering failure."""


def _call(tmp_path: Path, texts: list[str], proposals: dict[str, str], session: Session) -> tuple[list[str], Any]:
    kept: list[Any] = []
    with _withholding():
        output = _protect(tmp_path, texts, proposals, session, kept=kept)
    return list(output["text_replaced"]), kept[0].session_changes


def _stored(session: Session) -> str:
    return session.snapshot().to_bytes().decode("utf-8").lower()


@pytest.mark.parametrize("withheld_first", [True, False], ids=["withheld-first", "released-first"])
def test_an_assignment_a_released_record_uses_is_kept_and_a_withheld_records_own_is_not(
    tmp_path: Path, withheld_first: bool
) -> None:
    session = Session(stable_replacements=True)
    texts = [f"Alice met Bob. {HOLD}", "Alice."]
    released, changes = _call(
        tmp_path, texts if withheld_first else texts[::-1], {"Alice": "Erin", "Bob": "Finn"}, session
    )
    assert released == ["Erin."]
    assert _slots(session) == {("first_name", "alice"): "Erin"}
    assert "bob" not in _stored(session) and "finn" not in _stored(session)
    assert changes == SessionCallChanges(added=1)
    restored = Session.restore(SessionSnapshot.from_bytes(session.snapshot().to_bytes()))
    again, changes = _call(tmp_path, ["Alice."], {"Alice": "Gail"}, restored)
    assert again == ["Erin."]
    assert changes == SessionCallChanges(reused=1)
    # Bob's withheld proposal reserved nothing: another value may take it.
    other, _ = _call(tmp_path, ["Dave."], {"Dave": "Finn"}, restored)
    assert other == ["Finn."]


def test_a_call_that_releases_no_record_keeps_nothing(tmp_path: Path) -> None:
    session = Session(stable_replacements=True)
    before = session.snapshot().to_bytes()
    released, changes = _call(
        tmp_path, [f"Alice met Bob. {HOLD}", f"Alice. {HOLD}"], {"Alice": "Erin", "Bob": "Finn"}, session
    )
    assert released == []
    assert session.snapshot().to_bytes() == before
    assert changes == SessionCallChanges()


def test_a_minted_placeholder_a_released_record_uses_is_kept_for_the_session(tmp_path: Path) -> None:
    session = Session(stable_replacements=True)
    # Alice's proposal is the withheld record's own Bob, so her first substitute is a placeholder.
    texts = [f"Alice met Bob. {HOLD}", "Alice."]
    released, changes = _call(tmp_path, texts, {"Alice": "Bob", "Bob": "Finn"}, session)
    assert released == ["[SUBSTITUTE_FIRST_NAME_1]."]
    assert _slots(session) == {("first_name", "alice"): "[SUBSTITUTE_FIRST_NAME_1]"}
    assert "finn" not in _stored(session)
    assert changes == SessionCallChanges(added=1, placeholders_protected=1)
    again, _ = _call(tmp_path, ["Alice."], {"Alice": "Zed"}, session)
    assert again == ["[SUBSTITUTE_FIRST_NAME_1]."]


def test_a_withheld_records_fallback_marker_is_not_kept(tmp_path: Path) -> None:
    session = Session(stable_replacements=True)
    # In the record with the real Bob, Alice takes a placeholder for that record only; that record is withheld.
    texts = ["Alice is here.", f"Alice and Bob. {HOLD}"]
    released, changes = _call(tmp_path, texts, {"Alice": "Bob", "Bob": "Carl"}, session)
    assert released == ["Bob is here."]
    assert _slots(session) == {("first_name", "alice"): "Bob"}
    assert _slots(session, "substitute-fallback") == {}
    assert changes == SessionCallChanges(added=1, placeholders_protected=1)


def test_an_assignment_only_a_withheld_record_rendered_is_not_kept_but_the_released_fallback_is(tmp_path: Path) -> None:
    session = Session(stable_replacements=True)
    # The withheld record fixes Alice's Bob; the released record, holding the real Bob, renders a placeholder for her.
    texts = [f"Alice is here. {HOLD}", "Alice and Bob."]
    released, changes = _call(tmp_path, texts, {"Alice": "Bob", "Bob": "Carl"}, session)
    assert released == ["[SUBSTITUTE_FIRST_NAME_1] and Carl."]
    assert _slots(session) == {("first_name", "bob"): "Carl"}
    assert set(_slots(session, "substitute-fallback")) == {("first_name", "[substitute_first_name_1]")}
    assert changes == SessionCallChanges(added=1, fallbacks=1, placeholders_protected=1)


@pytest.mark.parametrize("preview", [False, True], ids=["run", "preview"])
@pytest.mark.parametrize("primed", [False, True], ids=["new-session", "held-assignments"])
def test_a_call_that_raises_after_its_records_were_released_leaves_the_session_unchanged(
    tmp_path: Path, preview: bool, primed: bool
) -> None:
    session = Session(stable_replacements=True)
    if primed:
        _protect(tmp_path, ["Dave."], {"Dave": "Gus"}, session)
    before, revision = session.snapshot().to_bytes(), session.revision

    def broken(*_: Any) -> None:
        raise RuntimeError("after the graph returned")

    with patch.object(route, "_flag_placeholders", broken), pytest.raises(RuntimeError):
        _protect(tmp_path, ["Alice met Dave."], {"Alice": "Erin", "Dave": "Hal"}, session, preview=preview)
    assert session.snapshot().to_bytes() == before
    assert session.revision == revision
    # The retry decides Alice again, and the Session takes that call's assignment.
    kept: list[Any] = []
    retried = _protect(
        tmp_path, ["Alice met Dave."], {"Alice": "Ivy", "Dave": "Hal"}, session, preview=preview, kept=kept
    )
    assert list(retried["text_replaced"]) == ["Ivy met Gus." if primed else "Ivy met Hal."]
    assert _slots(session)[("first_name", "alice")] == "Ivy"
    expected = SessionCallChanges(added=1, reused=1) if primed else SessionCallChanges(added=2)
    assert kept[0].session_changes == expected


def test_a_record_failing_at_rendering_raises_the_call_and_leaves_the_session_unchanged(tmp_path: Path) -> None:
    """The stock route: one record's rendering failure raises the call after the map step decided every record and
    the other record's output was available."""
    session = Session(stable_replacements=True)
    before = session.snapshot().to_bytes()
    real = route._apply_uses

    def apply(text: str, edits: Any) -> str:
        if text == "Bob.":
            raise _Rendering
        return real(text, edits)

    with patch.object(route, "_apply_uses", apply), pytest.raises(_Rendering):
        _protect(tmp_path, ["Alice met Bob.", "Bob."], {"Alice": "Erin", "Bob": "Finn"}, session)
    assert session.snapshot().to_bytes() == before


def test_a_fallback_a_withheld_record_marked_first_is_kept_when_a_released_record_renders_it(tmp_path: Path) -> None:
    session = Session(stable_replacements=True)
    _protect(tmp_path, ["Alice is here."], {"Alice": "Bob"}, session)
    # Both records hold the real Bob, so Alice falls back to Zed in each; the withheld record marks Zed first.
    texts = [f"Alice and Bob. {HOLD}", "Alice and Bob met."]
    released, changes = _call(tmp_path, texts, {"Alice": "Zed", "Bob": "Carl"}, session)
    assert released == ["Zed and Carl met."]
    assert _slots(session) == {("first_name", "alice"): "Bob", ("first_name", "bob"): "Carl"}
    assert set(_slots(session, "substitute-fallback")) == {("first_name", "zed")}
    assert changes == SessionCallChanges(added=1, fallbacks=1)


@pytest.mark.parametrize("preview", [False, True], ids=["run", "preview"])
def test_an_interrupt_while_the_call_reports_telemetry_leaves_the_session_unchanged(
    tmp_path: Path, preview: bool
) -> None:
    """Telemetry is the last thing ``run`` and ``preview`` do; it swallows errors but not an interrupt."""
    session = Session(stable_replacements=True)
    before = session.snapshot().to_bytes()

    def interrupted(*_: Any, **__: Any) -> None:
        raise KeyboardInterrupt

    with patch.object(Anonymizer, "_maybe_emit_telemetry", interrupted), pytest.raises(KeyboardInterrupt):
        _protect(tmp_path, ["Alice."], {"Alice": "Erin"}, session, preview=preview)
    assert session.snapshot().to_bytes() == before
    released, changes = _call(tmp_path, ["Alice."], {"Alice": "Ivy"}, session)
    assert (released, changes) == (["Ivy."], SessionCallChanges(added=1))


@pytest.mark.parametrize("shared", [False, True])
def test_flat_session_requires_a_protected_use_after_verification(tmp_path: Path, shared: bool) -> None:
    """Rendering succeeded, but the chosen email edit leaves part of a validated card visible."""
    email = "1111@helpdesk.example.test"
    crossing = "pay 4111 1111 1111 " + email
    sibling = "public@example.test"
    labels = ["credit_debit_card", "email"]
    rules = [a.BuiltinRegex(label=k, validate_matches_with_llm=False, detect_additional_matches=False) for k in labels]
    config = a.AnonymizerConfig(
        detect=a.Detect(entity_labels=labels, regex_rules=rules), replace=a.Substitute(consistency="session")
    )
    client = Anonymizer(artifact_path=tmp_path, data_designer_run_config=a.RunConfig(otel_metrics_port=None))
    session = Session(stable_replacements=True)
    answers = SlotAnswers({email: "first@example.test", sibling: "safe@example.test"})

    def run(rows: list[tuple[str, str]]) -> AnonymizerResult:
        data = a.TextRecordsInput(records=[a.TextRecord(id=key, text=text) for key, text in rows])
        with patch.object(client._replace_runner, "_llm_workflow", answers):
            return client.run(data=data, config=config, session=session)

    rows = [("risk", crossing), ("ok", sibling)]
    if shared:
        rows.append(("shared", email))
    first = run(rows)
    assert not first.outcome(0).protected and first.outcome(1).protected
    assert first.session_changes == SessionCallChanges(added=2 if shared else 1)
    before = session.snapshot().to_bytes()
    session = Session.restore(SessionSnapshot.from_bytes(before))
    answers.names[email] = "fresh@example.test"
    retry = run(rows[::-1])
    assert not retry.outcome(len(rows) - 1).protected
    assert session.snapshot().to_bytes() == before
    failed_only = run(rows[:1])
    assert failed_only.session_changes == SessionCallChanges()
    assert session.snapshot().to_bytes() == before
    corrected = run([("risk", email)])
    assert corrected.outcome(0).protected
    assert _slots(session)[("email", email)] == ("first@example.test" if shared else "fresh@example.test")
