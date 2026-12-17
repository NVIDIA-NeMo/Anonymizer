# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every placeholder the Substitute map step places is on its ``placeholders`` output, so the ``placeholder_in_text``
advisory and ``review_findings`` see it: a refused proposal and a composed name in record mode, and a composed name
under a stable Session."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from anonymizer import ReviewFinding
from anonymizer.engine.graph_core.session import Session
from anonymizer.engine.replace import route
from tests.engine import test_replace_session as trs
from tests.engine.test_replace_session import _protect

COMPOSED_LABELS = {"Erin": "first_name", "Quill": "last_name", "Stone": "last_name"}
COMPOSED = {"Erin": "Kim", "Quill": "Rowe", "Alice": "Erin", "Stone": "Quill"}


def _spy_recorded(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...] | None]:
    """The placeholders each row's map step recorded, in row order, as ``placeholder_in_text`` reads them."""
    recorded: list[tuple[str, ...] | None] = []
    verify = route._verify_placeholder_in_text

    def spy(text, source, mentions, replacement_map, placeholders, assess):
        recorded.append(placeholders)
        return verify(text, source, mentions, replacement_map, placeholders, assess)

    monkeypatch.setattr(route, "_verify_placeholder_in_text", spy)
    return recorded


@pytest.mark.parametrize(
    ("labels", "texts", "proposals", "stable", "expected", "placed"),
    [
        (
            {},
            ["Alice met Bob."],
            {"Alice": "Bob", "Bob": "Zed"},
            False,
            "[SUBSTITUTE_FIRST_NAME_1] met Zed.",
            [{"[SUBSTITUTE_FIRST_NAME_1]"}],
        ),
        (
            {},
            ["Alice met Bob. Carol met Dave."],
            {"Alice": "Bob", "Bob": "Zed", "Carol": "Dave", "Dave": "Paris"},
            False,
            "[SUBSTITUTE_FIRST_NAME_1] met Zed. [SUBSTITUTE_FIRST_NAME_2] met Paris.",
            [{"[SUBSTITUTE_FIRST_NAME_1]", "[SUBSTITUTE_FIRST_NAME_2]"}],
        ),
        (
            COMPOSED_LABELS,
            ["Erin Quill called.", "Alice Stone called."],
            COMPOSED,
            False,
            "Erin [SUBSTITUTE_LAST_NAME_1] called.",
            [set(), {"[SUBSTITUTE_LAST_NAME_1]"}],
        ),
        (
            COMPOSED_LABELS,
            ["Erin Quill called.", "Alice Stone called."],
            COMPOSED,
            True,
            "Erin [SUBSTITUTE_LAST_NAME_1] called.",
            [set(), {"[SUBSTITUTE_LAST_NAME_1]"}],
        ),
    ],
    ids=["record-refused", "record-two-refused", "record-composed", "session-composed"],
)
def test_each_placed_placeholder_raises_the_finding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    labels: dict[str, str],
    texts: list[str],
    proposals: dict[str, str],
    stable: bool,
    expected: str,
    placed: list[set[str]],
) -> None:
    monkeypatch.setattr(trs, "LABELS", {**trs.LABELS, **labels})
    recorded = _spy_recorded(monkeypatch)
    kept: list[Any] = []
    session = Session(stable_replacements=True) if stable else None
    output = _protect(tmp_path, texts, proposals, session=session, kept=kept)
    (result,) = kept
    row = len(texts) - 1

    assert output["text_replaced"].tolist()[row] == expected
    # Exactly the placeholders placed, per row: no row records one it did not place.
    rows = [p for p in recorded if p is not None]
    assert len(rows) == len(recorded)
    assert [set(p) for p in rows] == placed
    assert all(len(p) == len(set(p)) for p in rows)
    advisory = next(a for a in result.outcome(row).advisories if a.check == "placeholder_in_text")
    assert advisory.status == "failed"
    assert result.findings(row) == (ReviewFinding.PLACEHOLDER_IN_OUTPUT,)
    assert output["review_findings"].tolist()[row] == ["placeholder_in_output"]


def test_a_row_without_a_placeholder_record_could_not_assess(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    record_outputs = route._record_outputs

    def without_record(*args: Any, **kwargs: Any) -> Any:
        outputs = record_outputs(*args, **kwargs)
        return {**outputs, "placeholders": None} if isinstance(outputs, dict) else outputs

    monkeypatch.setattr(route, "_record_outputs", without_record)
    kept: list[Any] = []
    _protect(tmp_path, ["Alice met Bob."], {"Alice": "Bob", "Bob": "Zed"}, kept=kept)
    (result,) = kept

    advisory = next(a for a in result.outcome(0).advisories if a.check == "placeholder_in_text")
    assert (advisory.status, advisory.cause) == ("could_not_assess", "no_placeholder_record")
    assert result.findings(0) == (ReviewFinding.COULD_NOT_ASSESS,)
