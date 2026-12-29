# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Substitutes that, side by side or beside kept text, spell another Record's full name: the last slot under the
match takes a placeholder in that Record only, in record and session modes, whichever Record comes first."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from anonymizer.engine.graph_core.session import BY_VALUE, Session
from tests.engine import test_replace_session as trs
from tests.engine.test_replace_session import _protect

MODES = pytest.mark.parametrize("stable", [False, True], ids=["record", "session"])
ORDERS = pytest.mark.parametrize("other_first", [True, False], ids=["other-first", "other-second"])
P_FN, P_LN = "[SUBSTITUTE_FIRST_NAME_1]", "[SUBSTITUTE_LAST_NAME_1]"


def _run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    labels: dict[str, str],
    texts: list[str],
    proposals: dict[str, str],
    *,
    stable: bool,
    other_first: bool,
    session: Session | None = None,
) -> str:
    """The second text's output, the other Record placed first or second."""
    monkeypatch.setattr(trs, "LABELS", {**trs.LABELS, **labels})
    ordered = texts if other_first else texts[::-1]
    session = session or (Session(stable_replacements=True) if stable else None)
    output = list(_protect(tmp_path, ordered, proposals, session=session)["text_replaced"])
    return output[1] if other_first else output[0]


@MODES
@ORDERS
def test_two_substitutes_spelling_another_records_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stable: bool, other_first: bool
) -> None:
    labels = {"Erin": "first_name", "Quill": "last_name", "Stone": "last_name"}
    proposals = {"Erin": "Kim", "Quill": "Rowe", "Alice": "Erin", "Stone": "Quill"}
    texts = ["Erin Quill called.", "Alice Stone called."]
    out = _run(tmp_path, monkeypatch, labels, texts, proposals, stable=stable, other_first=other_first)
    assert out == f"Erin {P_LN} called."


@MODES
@ORDERS
@pytest.mark.parametrize(
    ("text", "proposals", "expected"),
    [
        ("Alice Vale called.", {"Alice": "Erin"}, f"{P_FN} Vale called."),
        ("Erin Stone called.", {"Stone": "Vale"}, f"Erin {P_LN} called."),
    ],
    ids=["kept-text-right", "kept-text-left"],
)
def test_one_substitute_beside_kept_text_spelling_another_records_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stable: bool,
    other_first: bool,
    text: str,
    proposals: dict[str, str],
    expected: str,
) -> None:
    labels = {"Erin Vale": "first_name", "Stone": "last_name"}
    texts = ["Erin Vale called.", text]
    proposals = {"Erin Vale": "Kim Rowe", **proposals}
    out = _run(tmp_path, monkeypatch, labels, texts, proposals, stable=stable, other_first=other_first)
    assert out == expected


def test_the_placeholder_stays_local_to_the_record_under_a_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the Record whose text composed the name shows the placeholder, and the Session does not store it. The
    Session keeps the slot's own substitute when another returned Record renders it, and nothing for the slot when
    none does."""
    session = Session(stable_replacements=True)
    labels = {"Erin": "first_name", "Quill": "last_name", "Stone": "last_name"}
    proposals = {"Erin": "Kim", "Quill": "Rowe", "Alice": "Erin", "Stone": "Quill"}
    texts = ["Erin Quill called.", "Alice Stone called."]
    out = _run(tmp_path, monkeypatch, labels, texts, proposals, stable=True, other_first=True, session=session)
    placeholder = "[SUBSTITUTE_LAST_NAME_1]"
    assert placeholder in "".join(out)
    assert session._view().lookup((BY_VALUE, "", "stone")) is None
    assert not session._view().assigned_elsewhere(placeholder, (BY_VALUE, "", "stone"))
    # A Record that renders Stone's own substitute, in the same call, makes the Session keep it.
    session = Session(stable_replacements=True)
    _run(
        tmp_path,
        monkeypatch,
        labels,
        [*texts, "Stone left."],
        proposals,
        stable=True,
        other_first=True,
        session=session,
    )
    assert session._view().lookup((BY_VALUE, "", "stone")) == "Quill"


def test_a_composed_name_placeholder_is_counted_under_its_own_cause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trs, "LABELS", {**trs.LABELS, "Erin": "first_name", "Quill": "last_name", "Stone": "last_name"})
    proposals = {"Erin": "Kim", "Quill": "Rowe", "Alice": "Erin", "Stone": "Quill"}
    results: list[Any] = []
    session = Session(stable_replacements=True)
    _protect(tmp_path, ["Erin Quill called.", "Alice Stone called."], proposals, session, results)
    (changes,) = results
    assert (changes.placeholders_composed, changes.placeholders_protected) == (1, 0)


@MODES
@pytest.mark.parametrize("surname", ["Stone", "Last"])
def test_a_name_left_with_no_substitute_to_replace_is_not_released(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stable: bool, surname: str
) -> None:
    """The proposed surname spells "Erin Quill" beside kept "Erin", so it takes a placeholder. This completes
    another protected identifier with no editable substitute left. The row fails the required check, even though
    the added-value advisory and audit exclude "Last" inside the placeholder's LAST_NAME label."""
    token_name = f"Erin {P_LN}"
    labels = {"Erin Quill": "first_name", token_name: "first_name", surname: "last_name"}
    monkeypatch.setattr(trs, "LABELS", {**trs.LABELS, **labels})
    proposals = {"Erin Quill": "Kim Rowe", token_name: "Ann Lee", surname: "Quill"}
    texts = ["Erin Quill called.", f"{token_name} called.", f"Erin {surname} called."]
    kept: list[Any] = []
    session = Session(stable_replacements=True) if stable else None
    output = _protect(tmp_path, texts, proposals, session=session, kept=kept)
    (result,) = kept
    assert output["text_replaced"].iloc[2] is None
    assert result.trace_dataframe["text_replaced"].iloc[2] == f"Erin {P_LN} called."
    outcome = result.outcome(2)
    assert (outcome.qualification, outcome.protected) == ("not_met", False)
    assert [reason.cause for reason in outcome.reasons] == ["identifier_in_output"]
    checks = {a.check: a.status for a in outcome.advisories}
    assert checks["no_detected_value_added"] == "passed"
    assert checks["placeholder_in_text"] == "failed"
    (leftover,) = result.leftovers(2)
    assert not leftover.output_spans


SPELLINGS = pytest.mark.parametrize(
    ("texts", "labels", "proposals", "expected"),
    [
        (
            ["Erin Quill called.", "Alice Stone called. STONE left."],
            {"STONE": "last_name"},
            {"STONE": "QUILL"},
            f"Erin {P_LN} called. {P_LN} left.",
        ),
        (
            ["Erin Quill called.", "Alice STONE called. Stone left."],
            {"STONE": "last_name"},
            {"STONE": "QUILL"},
            f"Erin {P_LN} called. {P_LN} left.",
        ),
        (
            ["Erin Quill called.", "Alice Stone  Ray called. Stone Ray left."],
            {"Stone  Ray": "last_name", "Stone Ray": "last_name"},
            {"Stone  Ray": "Quill", "Stone Ray": "Quill"},
            f"Erin {P_LN} called. {P_LN} left.",
        ),
        (
            ["Erin Quill called.", "Alice Stone called. ALICE STONE left."],
            {"STONE": "last_name", "ALICE": "first_name"},
            {"STONE": "QUILL", "ALICE": "ERIN"},
            f"Erin {P_LN} called. ERIN {P_LN} left.",
        ),
        (["Erin Quill called.", "Alice Stone called."], {}, {}, f"Erin {P_LN} called."),
    ],
    ids=["case", "upper-first", "whitespace", "both-compose", "once"],
)


@MODES
@SPELLINGS
def test_every_spelling_of_a_refused_value_takes_one_placeholder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stable: bool,
    texts: list[str],
    labels: dict[str, str],
    proposals: dict[str, str],
    expected: str,
) -> None:
    """Spellings the Session folds to one value (case, runs of whitespace) are one key of the composed-name rule:
    each mention takes the one placeholder, numbered and labelled as the first mention's, wherever the match is."""
    labels = {"Erin": "first_name", "Quill": "last_name", "Stone": "last_name", **labels}
    proposals = {"Erin": "Kim", "Quill": "Rowe", "Alice": "Erin", "Stone": "Quill", **proposals}
    out = _run(tmp_path, monkeypatch, labels, texts, proposals, stable=stable, other_first=True)
    assert out == expected


@MODES
def test_an_accent_spelling_the_fold_keeps_apart_is_another_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stable: bool
) -> None:
    """The fold does not compose accents, so ``Stén`` (decomposed) and ``Stén`` are two values: the
    composed name refuses only the first. Under a Session the second cannot take the first's substitute, so it has
    its own placeholder, numbered first because it is minted before the composed-name step."""
    nfd, nfc = "Stén", "Stén"
    labels = {"Erin": "first_name", "Quill": "last_name", nfd: "last_name", nfc: "last_name"}
    proposals = {"Erin": "Kim", "Quill": "Rowe", "Alice": "Erin", nfd: "Quill", nfc: "Quill"}
    texts = ["Erin Quill called.", f"Alice {nfd} called. {nfc} left."]
    out = _run(tmp_path, monkeypatch, labels, texts, proposals, stable=stable, other_first=True)
    second = "[SUBSTITUTE_LAST_NAME_2]"
    assert out == (f"Erin {second} called. {P_LN} left." if stable else f"Erin {P_LN} called. Quill left.")


@MODES
@pytest.mark.parametrize(
    ("texts", "proposals"),
    [
        (["Erin Quill left.", "Alice Stone called. STONE left."], {"Stone": "Erin Quill", "STONE": "ERIN QUILL"}),
        (["Bob left.", "Alice Stone called. STONE left."], {"Stone": "Alice", "STONE": "ALICE"}),
    ],
    ids=["another-records-identifier", "own-value"],
)
def test_a_substitute_refused_whole_takes_one_placeholder_at_every_spelling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stable: bool, texts: list[str], proposals: dict[str, str]
) -> None:
    """A substitute that is itself another Record's identifier, or a value of its own Record, is refused for the
    value, not the spelling: both spellings show the one placeholder."""
    labels = {"Erin": "first_name", "Quill": "last_name", "Stone": "last_name", "STONE": "last_name"}
    proposals = {"Erin": "Kim", "Quill": "Rowe", "Bob": "Zed", "Alice": "Ada", **proposals}
    out = _run(
        tmp_path, monkeypatch, {**labels, "Ada": "first_name"}, texts, proposals, stable=stable, other_first=True
    )
    assert out == f"Ada {P_LN} called. {P_LN} left."


@MODES
def test_two_refused_values_with_two_spellings_each_are_numbered_by_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stable: bool
) -> None:
    """A value's spellings share one placeholder token, so the next refused value takes the next number."""
    labels = {"Erin": "first_name", "Ada": "first_name", "Quill": "last_name", "Rowe": "last_name"}
    labels |= {"Stone": "last_name", "STONE": "last_name", "Vale": "last_name", "VALE": "last_name"}
    proposals = {"Erin": "Kim", "Ada": "Lee", "Quill": "Ann", "Rowe": "Bea", "Alice": "Erin", "Bob": "Ada"}
    proposals |= {"Stone": "Quill", "STONE": "QUILL", "Vale": "Rowe", "VALE": "ROWE"}
    texts = ["Erin Quill met Ada Rowe.", "Alice Stone met Bob Vale. STONE and VALE left."]
    out = _run(tmp_path, monkeypatch, labels, texts, proposals, stable=stable, other_first=True)
    second = "[SUBSTITUTE_LAST_NAME_2]"
    assert out == f"Erin {P_LN} met Ada {second}. {P_LN} and {second} left."
