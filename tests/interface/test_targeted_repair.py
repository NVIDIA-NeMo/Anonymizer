# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Repair one assessed draft through real staged and combined workflows with scripted responses."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import anonymizer as a
from tests.interface import test_rewrite_overlap_route as route

_FACTS = "sent 14 crates to the café.\nKeep ticket 37 open until Monday."
_SOURCE = f"Alice Smith {_FACTS}"
_DRAFT = f"The only captain {_FACTS}"
_FIXED = f"A worker {_FACTS}"
_EDIT = {"edits": [{"before": "The only captain", "after": "A worker"}]}


def _person(view: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
    return (a.DetectedSpan(0, 11, "first_name", view.text[:11]),)


@pytest.fixture
def scripted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[a.Anonymizer, dict[str, list[str]]]:
    calls: dict[str, list[str]] = {}

    def client(*args: Any, **kwargs: Any) -> route._Client:
        return route._Client(calls)

    def privacy(prompt: str) -> str:
        yes = "The only captain" in prompt
        return json.dumps(
            {
                "answers": [
                    {"id": 1, "answer": "yes" if yes else "no", "reason": "Role.", "confidence": 1.0, "evidence": []}
                ]
            }
        )

    monkeypatch.setattr(route.client_factory, "create_model_client", client)
    monkeypatch.setitem(route._REPLIES, "rewriter", json.dumps({"rewritten_text": _DRAFT}))
    monkeypatch.setitem(route._REPLIES, "privacy", privacy)
    sdk = a.Anonymizer(
        model_providers=route._PROVIDERS,
        artifact_path=tmp_path,
        data_designer_run_config=a.RunConfig(otel_metrics_port=None),
    )
    return sdk, calls


@pytest.mark.parametrize("combined", [False, True])
def test_repair_changes_only_quoted_text_and_repeats_checks(
    scripted: tuple[a.Anonymizer, dict[str, list[str]]], monkeypatch: pytest.MonkeyPatch, combined: bool
) -> None:
    sdk, calls = scripted
    data = a.bind([{"id": 1, "body": _SOURCE}], fields=["body"])

    def run(targeted: bool) -> a.BoundResult:
        proposal = _EDIT if targeted else {"rewritten_text": "A worker sent crates."}
        monkeypatch.setitem(route._REPLIES, "repair", json.dumps(proposal))
        plan = data.detect(a.Detect(entity_labels=["first_name"], builtin_regexes=False), detector=_person).rewrite(
            a.Rewrite(
                use_combined_graph=combined,
                targeted_repair=targeted,
                max_repair_iterations=1,
                evaluator=a.check_source_names,
            )
        )
        return sdk.execute(plan)

    stock = run(False)
    targeted = run(True)
    assert len(calls["privacy"]) == 4
    assert ["<targeted_edits>" in call for call in calls["repair"]] == [False, True]
    assert stock.released == {1: {"body": "A worker sent crates."}}
    assert targeted.released == {1: {"body": _FIXED}}
    first, last = targeted.field(1, "body").rounds
    assert [(r.revision, r.attempts_left, r.candidate, r.finding_status) for r in (first, last)] == [
        (0, 1, _DRAFT, "pass"),
        (1, 0, _FIXED, "pass"),
    ]
    assert first.privacy and last.privacy and first.privacy != last.privacy
    choice = a.compare_rewrites(data, [stock, targeted], minimum_characters=1)
    assert choice.index == 1 and choice.candidates[1].missing_words == 0


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("corrected", [False, True])
def test_edit_corrections_stay_within_one_round(
    scripted: tuple[a.Anonymizer, dict[str, list[str]]],
    monkeypatch: pytest.MonkeyPatch,
    combined: bool,
    corrected: bool,
) -> None:
    sdk, calls = scripted

    def respond(prompt: str) -> str:
        if corrected and len(calls["repair"]) == 4:
            return json.dumps(_EDIT)
        return json.dumps({"edits": [{"before": "stale quote", "after": "A worker"}]})

    monkeypatch.setitem(route._REPLIES, "repair", respond)
    data = a.bind([{"id": 1, "body": _SOURCE}], fields=["body"])
    cfg = a.AnonymizerConfig(
        detect=a.Detect(entity_labels=["first_name"], builtin_regexes=False),
        rewrite=a.Rewrite(use_combined_graph=combined, targeted_repair=True, max_repair_iterations=1),
        emit_telemetry=False,
    )
    result = sdk.run(data=data, config=cfg, detector=_person)
    assert len(calls["repair"]) == 4
    assert len(result.field(1, "body").rounds) == len(calls["privacy"]) == 1 + corrected
    assert result.released == ({1: {"body": _FIXED}} if corrected else {})
