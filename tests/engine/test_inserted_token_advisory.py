# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The added-value advisories (``no_detected_value_added``, ``undetected_value_kept``) skip text inside a token
Replace wrote: a detected "Court" (label ``court_name``) is not added back by ``[REDACTED_COURT_NAME]``, a Hash token
or a Substitute placeholder. A detected value that really reaches the output is still flagged."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from anonymizer.config.replace_strategies import Hash, Redact, ReplaceMethod
from anonymizer.engine.value_matching import format_cause
from tests.engine import test_replace_session
from tests.engine.test_replace_session import _protect


@pytest.fixture(autouse=True)
def _court(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(test_replace_session.LABELS, "Court", "court_name")


def _advisories(result: Any, row: int) -> dict[str, tuple[str, str]]:
    return {a.check: (a.status, a.cause) for a in result.outcome(row).advisories}


@pytest.mark.parametrize(
    ("strategy", "replaced"),
    [
        pytest.param(Redact(), "The [REDACTED_COURT_NAME] ruled.", id="redact"),
        pytest.param(Hash(key="k" * 32), "The <HASH_COURT_NAME_38e54b3d7b25> ruled.", id="hash"),
    ],
)
def test_a_value_inside_the_inserted_token_is_not_added(tmp_path: Path, strategy: ReplaceMethod, replaced: str) -> None:
    kept: list[Any] = []
    output = _protect(tmp_path, ["The Court ruled."], {}, strategy=strategy, kept=kept)

    assert output["text_replaced"].tolist() == [replaced]
    advisories = _advisories(kept[0], 0)
    assert advisories["no_detected_value_added"] == ("passed", "")
    assert advisories["undetected_value_kept"] == ("passed", "")


def test_a_value_inside_a_placed_placeholder_is_not_added(tmp_path: Path) -> None:
    kept: list[Any] = []
    output = _protect(tmp_path, ["Court met Dave."], {"Court": "Dave", "Dave": "Zed"}, kept=kept)

    assert output["text_replaced"].tolist() == ["[SUBSTITUTE_COURT_NAME_1] met Zed."]
    advisories = _advisories(kept[0], 0)
    assert advisories["no_detected_value_added"] == ("passed", "")
    assert advisories["placeholder_in_text"] == ("failed", "placeholders:1")


def test_a_value_the_output_really_holds_is_still_flagged(tmp_path: Path) -> None:
    """Control: a substitute the model chose is not a token, so a detected value inside it counts; an undetected
    occurrence beside a Redact tag is still kept."""
    kept: list[Any] = []
    output = _protect(tmp_path, ["Court met Bob."], {"Court": "Dave", "Bob": "Court Hall"}, kept=kept)
    assert output["text_replaced"].tolist() == ["Dave met Court Hall."]
    assert _advisories(kept[0], 0)["no_detected_value_added"] == ("failed", "e0:N1,D1,O1")

    kept = []
    output = _protect(tmp_path, ["The Court and the court."], {}, strategy=Redact(), kept=kept)
    assert output["text_replaced"].tolist() == ["The [REDACTED_COURT_NAME] and the court."]
    assert _advisories(kept[0], 0)["undetected_value_kept"] == ("failed", "e0:N2,D1,O1")


def _agrees(result: Any, row: int, check: str) -> str:
    """The advisory's cause, checked against ``result.leftovers(row)``: the audit counts what the check counted."""
    cause = _advisories(result, row)[check][1]
    leftovers = result.leftovers(row)
    over = [x for x in leftovers if (x.over_bound if check == "no_detected_value_added" else x.undetected_kept)]
    assert format_cause(over) == cause
    return cause


def test_a_label_spelled_in_a_model_written_substitute_still_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a placeholder is a token: "city" inside the model's "the city of Lyon" is the detected value."""
    monkeypatch.setitem(test_replace_session.LABELS, "city", "location")
    kept: list[Any] = []
    output = _protect(tmp_path, ["Paris is a city."], {"Paris": "the city of Lyon", "city": "town"}, kept=kept)

    assert output["text_replaced"].tolist() == ["the city of Lyon is a town."]
    assert _advisories(kept[0], 0)["no_detected_value_added"][0] == "failed"
    assert _agrees(kept[0], 0, "no_detected_value_added") == "e1:N1,D1,O1"


def test_a_redact_template_without_the_label_field_skips_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A literal template is not a label spelling, even when it equals the label."""
    monkeypatch.setitem(test_replace_session.LABELS, "Alice", "alice")
    kept: list[Any] = []
    output = _protect(tmp_path, ["Alice ran."], {}, strategy=Redact(format_template="alice"), kept=kept)

    assert output["text_replaced"].tolist() == ["alice ran."]
    assert _advisories(kept[0], 0)["no_detected_value_added"][0] == "failed"
    assert _agrees(kept[0], 0, "no_detected_value_added") == "e0:N1,D1,O1"


def test_a_label_that_spells_the_value_is_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """By design: a configured label that spells the value ("alice" for "Alice") renders as a label, not the value."""
    monkeypatch.setitem(test_replace_session.LABELS, "Alice", "alice")
    kept: list[Any] = []
    output = _protect(tmp_path, ["Alice ran."], {}, strategy=Redact(), kept=kept)

    assert output["text_replaced"].tolist() == ["[REDACTED_ALICE] ran."]
    assert _advisories(kept[0], 0)["no_detected_value_added"] == ("passed", "")
    assert _agrees(kept[0], 0, "no_detected_value_added") == ""
