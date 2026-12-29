# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline caller recipe: explicit facts are not an automatic privacy classifier."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import anonymizer as a
from anonymizer.interface.results import AnonymizerResult
from tests.interface import test_rewrite_overlap_route as route
from tests.local_private.safe_facts import safe_facts_review

_SOURCE = "Alice met Customer Mira Chen. 14 crates arrived Monday. Account 938271."
_DRAFT = "A customer met Mira Chen. The shipment arrived. Account 938271."
_FACT = "14 crates arrived Monday."
_SECRET = "938271"


@pytest.fixture
def prompts(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    seen: dict[str, list[str]] = {}
    monkeypatch.setattr(route.client_factory, "create_model_client", lambda *args, **kwargs: route._Client(seen))
    return seen


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("budget", [0, 2, 3])
def test_explicit_facts_require_fresh_privacy_and_local_review(
    tmp_path: Path, prompts: dict[str, list[str]], monkeypatch: pytest.MonkeyPatch, combined: bool, budget: int
) -> None:
    # Only Alice is detected: the independent role-based name rule must find Mira Chen.
    monkeypatch.setattr(route, "_TEXT", _SOURCE)
    monkeypatch.setattr(route, "_ENTITIES", [("Alice", "first_name", 0, 5)])
    monkeypatch.setitem(
        route._REPLIES,
        "replacement",
        json.dumps({"replacements": [{"original": "Alice", "label": "first_name", "synthetic": "Syn8ae10d"}]}),
    )
    monkeypatch.setitem(route._REPLIES, "rewriter", json.dumps({"rewritten_text": _DRAFT}))
    path = tmp_path / "input.csv"
    pd.DataFrame({"text": [_SOURCE]}).to_csv(path, index=False)
    sdk = a.Anonymizer(
        model_providers=route._PROVIDERS, artifact_path=tmp_path / "artifacts", detection_workflow=route._Custom()
    )
    evaluator, repair = safe_facts_review((_FACT,), _SECRET)
    config = a.AnonymizerConfig(
        rewrite=a.Rewrite(
            use_combined_graph=combined, max_repair_iterations=budget, evaluator=evaluator, repair=repair
        ),
        emit_telemetry=False,
    )
    result = sdk.run(config=config, data=a.AnonymizerInput(source=str(path), text_column="text"))
    row = result.dataframe.iloc[0]
    if budget < 3:
        assert row["text_rewritten"] is None
        assert result.outcome(0).qualification == "not_met"
        assert len(prompts["privacy"]) == budget + 1
    else:
        text = row["text_rewritten"]
        assert isinstance(text, str) and _FACT in text and _SECRET not in text
        assert "Mira" not in text and "Chen" not in text
        assert result.outcome(0).qualification == "met"
        assert len(prompts["privacy"]) == 4


def test_rejects_contradictory_or_empty_caller_declarations() -> None:
    for fact, secret in (("", "938271"), ("14 crates", ""), ("account 938271", "938271")):
        with pytest.raises(ValueError):
            safe_facts_review((fact,), secret)


def _run_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    source: str,
    draft: str,
    facts: tuple[str, ...],
    combined: bool,
    budget: int,
) -> AnonymizerResult:
    monkeypatch.setattr(route, "_TEXT", source)
    monkeypatch.setattr(route, "_ENTITIES", [("Alice", "first_name", 0, 5)])
    monkeypatch.setitem(
        route._REPLIES,
        "replacement",
        json.dumps({"replacements": [{"original": "Alice", "label": "first_name", "synthetic": "Syn8ae10d"}]}),
    )
    monkeypatch.setitem(route._REPLIES, "rewriter", json.dumps({"rewritten_text": draft}))
    path = tmp_path / "input.csv"
    pd.DataFrame({"text": [source]}).to_csv(path, index=False)
    sdk = a.Anonymizer(
        model_providers=route._PROVIDERS, artifact_path=tmp_path / "artifacts", detection_workflow=route._Custom()
    )
    evaluator, repair = safe_facts_review(facts, _SECRET)
    config = a.AnonymizerConfig(
        rewrite=a.Rewrite(
            use_combined_graph=combined, max_repair_iterations=budget, evaluator=evaluator, repair=repair
        ),
        emit_telemetry=False,
    )
    return sdk.run(config=config, data=a.AnonymizerInput(source=str(path), text_column="text"))


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize(
    "draft", ["114 crates arrived Monday.", "14 crates arrived Monday. 114 crates arrived Monday."]
)
def test_conflicting_quantity_is_withheld_without_appending(
    tmp_path: Path, prompts: dict[str, list[str]], monkeypatch: pytest.MonkeyPatch, combined: bool, draft: str
) -> None:
    result = _run_case(
        tmp_path, monkeypatch, source="Alice. " + _FACT, draft=draft, facts=(_FACT,), combined=combined, budget=3
    )
    assert result.dataframe.iloc[0]["text_rewritten"] is None
    assert result.outcome(0).qualification == "not_met"
    assert len(prompts["privacy"]) == 1


@pytest.mark.parametrize("combined", [False, True])
def test_dense_declared_facts_and_missing_source_fact(
    tmp_path: Path, prompts: dict[str, list[str]], monkeypatch: pytest.MonkeyPatch, combined: bool
) -> None:
    facts = tuple(f"{n} crates arrived on day {n}." for n in range(10, 34))
    source = "Alice. " + " ".join(facts)
    result = _run_case(
        tmp_path, monkeypatch, source=source, draft=" ".join(facts[:-1]), facts=facts, combined=combined, budget=1
    )
    assert result.dataframe.iloc[0]["text_rewritten"] == " ".join(facts)
    assert result.outcome(0).qualification == "met"
    assert len(prompts["privacy"]) == 2
    prompts.clear()
    missing = _run_case(
        tmp_path,
        monkeypatch,
        source=source,
        draft=" ".join(facts),
        facts=(*facts, "77 parcels delivered."),
        combined=combined,
        budget=1,
    )
    assert missing.dataframe.iloc[0]["text_rewritten"] is None
    assert missing.outcome(0).qualification == "not_met"
    assert len(prompts["privacy"]) == 1


@pytest.mark.parametrize("combined", [False, True])
def test_fresh_privacy_failure_after_fact_restoration_is_withheld(
    tmp_path: Path, prompts: dict[str, list[str]], monkeypatch: pytest.MonkeyPatch, combined: bool
) -> None:
    def privacy(prompt: str) -> str:
        answer = "yes" if _FACT in prompt else "no"
        return json.dumps(
            {
                "answers": [
                    {"id": i, "answer": answer, "confidence": 1.0, "reason": "test", "evidence": []} for i in (1, 2)
                ]
            }
        )

    monkeypatch.setitem(route._REPLIES, "privacy", privacy)
    result = _run_case(
        tmp_path,
        monkeypatch,
        source="Alice. " + _FACT,
        draft="A person shipped goods.",
        facts=(_FACT,),
        combined=combined,
        budget=1,
    )
    assert result.dataframe.iloc[0]["text_rewritten"] is None
    assert result.outcome(0).qualification == "not_met"
    assert len(prompts["privacy"]) == 2
    assert any(reason.check in {"high_leak", "leakage_within_threshold"} for reason in result.outcome(0).reasons)
