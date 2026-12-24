# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Substitute's ``placeholder_in_text`` advisory reads the placeholders the replacement-map fold minted and placed in
the row, never the rendered text: a placeholder-shaped string the input already holds, or one the model proposed, is
not a minted placeholder."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest

from anonymizer import ReviewFinding
from anonymizer.config.replace_strategies import Redact
from anonymizer.engine.graph_core.session import Session
from anonymizer.engine.replace.llm_replace_workflow import LlmReplaceResult, LlmReplaceWorkflow
from tests.engine.test_replace_session import _protect


def _advisories(result: Any, row: int) -> dict[str, str]:
    return {a.check: a.status for a in result.outcome(row).advisories}


def test_only_a_minted_placeholder_raises_the_finding(tmp_path: Path) -> None:
    kept: list[Any] = []
    texts = [
        "[SUBSTITUTE_FIRST_NAME_1] met Carol.",  # a literal placeholder in the input; nothing minted
        "Dave said hi.",  # the model proposes a placeholder-shaped substitute; nothing minted
        "Alice met Bob.",  # Alice's proposal is Bob, a value of the record: the fold mints a placeholder
    ]
    proposals = {"Carol": "Nora", "Dave": "[SUBSTITUTE_FIRST_NAME_7]", "Alice": "Bob", "Bob": "Zed"}
    output = _protect(tmp_path, texts, proposals, kept=kept)
    (result,) = kept

    assert output["text_replaced"].tolist() == [
        "[SUBSTITUTE_FIRST_NAME_1] met Nora.",
        "[SUBSTITUTE_FIRST_NAME_7] said hi.",
        "[SUBSTITUTE_FIRST_NAME_1] met Zed.",
    ]
    assert [_advisories(result, row)["placeholder_in_text"] for row in range(3)] == ["passed", "passed", "failed"]
    assert [result.findings(row) for row in range(3)] == [(), (), (ReviewFinding.PLACEHOLDER_IN_OUTPUT,)]
    assert output["review_findings"].tolist() == [[], [], ["placeholder_in_output"]]
    assert all(result.outcome(row).qualification == "met" for row in range(3))
    # The public column keeps its own rule: a placeholder-shaped substitute of the row's map, found in the text.
    assert output["placeholder_in_text"].tolist() == [False, True, True]


def test_redact_runs_no_placeholder_advisory(tmp_path: Path) -> None:
    kept: list[Any] = []
    output = _protect(tmp_path, ["Alice met Bob."], {}, strategy=Redact(), kept=kept)

    assert "placeholder_in_text" not in _advisories(kept[0], 0)
    assert "placeholder_in_text" not in output.columns
    assert kept[0].findings(0) == ()


def test_a_later_record_proposing_an_earlier_records_placeholder_is_not_placed(tmp_path: Path) -> None:
    """Record mode numbers placeholders per record, so a later record's proposal can equal a string the fold minted
    for an earlier one; it is that record's proposal, not a placeholder placed there."""
    kept: list[Any] = []
    texts = ["Alice met Bob.", "Dave said hi."]
    proposals = {"Alice": "Bob", "Bob": "Zed", "Dave": "[SUBSTITUTE_FIRST_NAME_1]"}
    output = _protect(tmp_path, texts, proposals, kept=kept)
    (result,) = kept

    assert output["text_replaced"].tolist() == [
        "[SUBSTITUTE_FIRST_NAME_1] met Zed.",
        "[SUBSTITUTE_FIRST_NAME_1] said hi.",
    ]
    assert [result.findings(row) for row in range(2)] == [(ReviewFinding.PLACEHOLDER_IN_OUTPUT,), ()]


def test_a_map_result_without_a_placeholder_record_could_not_assess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A map workflow that returns no placeholder record leaves the advisory undecided, never passed. Only the stable
    Session's pair map calls ``generate_validated_maps``; record mode's slot step always keeps the record."""
    original = LlmReplaceWorkflow.generate_validated_maps

    def without_record(self: LlmReplaceWorkflow, *args: Any, **kwargs: Any) -> LlmReplaceResult:
        return dataclasses.replace(original(self, *args, **kwargs), placeholders=None)

    monkeypatch.setattr(LlmReplaceWorkflow, "generate_validated_maps", without_record)
    kept: list[Any] = []
    session = Session(stable_replacements=True)
    _protect(tmp_path, ["Alice met Bob."], {"Alice": "Bob", "Bob": "Zed"}, session=session, kept=kept)
    (result,) = kept

    advisory = next(a for a in result.outcome(0).advisories if a.check == "placeholder_in_text")
    assert (advisory.status, advisory.cause) == ("could_not_assess", "no_placeholder_record")
    assert result.findings(0) == (ReviewFinding.COULD_NOT_ASSESS,)
