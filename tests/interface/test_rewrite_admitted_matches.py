# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rewrite withholds a field whose detection set aside an admitted regex match that its detected spans do not cover.

DataDesigner runs for real through the staged and combined workflows; only the HTTP client is scripted. Detection
is local: built-in and caller regex rules with model validation and augmentation off.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

import anonymizer as a
from tests.interface import test_rewrite_overlap_route as route

_CARD = "4111 1111 1111 1111"
_EMAIL = "1111@billing.example.com"
_CROSSING = f"Alice Smith pays with {_CARD}@billing.example.com today."
_DISJOINT = f"Alice Smith pays with {_CARD} and writes from bob@example.com today."
_SIBLING = "Alice Smith met a colleague."
_URL = "https://portal.example.com/u/bob@example.com"
_NESTED = f"Alice Smith opened {_URL} today."
_SYNTHETIC = {  # the URL first: it holds an address
    "Alice Smith": "Syn8ae10d",
    _URL: "https://example.org/page",
    _EMAIL: "user@example.org",
    "bob@example.com": "user@example.org",
    _CARD: "0000 0000 0000 0000",
}


def _local(label: str, pattern: str | None = None) -> Any:
    options = {"validate_matches_with_llm": False, "detect_additional_matches": False}
    if pattern is None:
        return a.BuiltinRegex(label=label, **options)
    return a.RegexRule(label=label, pattern=pattern, validator=lambda candidate: True, **options)


_DETECT = a.Detect(
    entity_labels=["first_name", "credit_debit_card", "email", "url"],
    regex_rules=[
        _local("first_name", "Alice Smith"),
        _local("credit_debit_card"),
        _local("email"),
        _local("url"),
    ],
)


def _record_line(prompt: str) -> str:
    """The Record as a prompt shows it last: the one line that names the synthetic person's source or its rewrite."""
    lines = [
        line
        for line in route._strings(json.loads(prompt))
        if "pays with" in line or "opened" in line or "met a" in line
    ]
    return re.sub(r"</?[a-z_]+>", "", lines[-1]).strip()


def _rewriter(prompt: str) -> str:
    text = _record_line(prompt)
    for value, synthetic in _SYNTHETIC.items():
        text = text.replace(value, synthetic)
    return json.dumps({"rewritten_text": text})


def _replacement(prompt: str) -> str:
    found = [
        {"original": value, "label": label, "synthetic": _SYNTHETIC[value]}
        for value, label in (
            ("Alice Smith", "first_name"),
            (_URL, "url"),
            (_EMAIL, "email"),
            ("bob@example.com", "email"),
            (_CARD, "credit_debit_card"),
        )
        if value in prompt
    ]
    return json.dumps({"replacements": found})


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    def start(
        texts: list[str], *, combined: bool, leak_first: bool = False
    ) -> tuple[a.BoundResult, dict[str, list[str]]]:
        calls: dict[str, list[str]] = {}

        def privacy(prompt: str) -> str:
            shown = "\n".join(route._strings(json.loads(prompt)))
            ids = [int(i) for i in re.findall(r'"id": (\d+),\s+"question"', shown)]
            assert ids
            leaks = leak_first and "today, as before." not in prompt and "pays with" in prompt
            answers = [
                {
                    "id": i,
                    "answer": "yes" if leaks and i == ids[0] else "no",
                    "confidence": 0.9,
                    "reason": "Read the text.",
                    "evidence": [],
                }
                for i in ids
            ]
            return json.dumps({"answers": answers})

        def repair(prompt: str) -> str:
            draft = next(line for line in reversed(route._strings(json.loads(prompt))) if "Syn8ae10d pays with" in line)
            return json.dumps({"rewritten_text": draft.strip().replace("today.", "today, as before.")})

        monkeypatch.setattr(route.client_factory, "create_model_client", lambda *args, **kwargs: route._Client(calls))
        for label in ("email", "credit_debit_card", "url"):
            monkeypatch.setitem(route._METHOD, label, "replace")
        monkeypatch.setitem(route._REPLIES, "rewriter", _rewriter)
        monkeypatch.setitem(route._REPLIES, "replacement", _replacement)
        monkeypatch.setitem(route._REPLIES, "privacy", privacy)
        monkeypatch.setitem(route._REPLIES, "repair", repair)
        sdk = a.Anonymizer(
            model_providers=route._PROVIDERS,
            artifact_path=tmp_path,
            data_designer_run_config=a.RunConfig(otel_metrics_port=None),
        )
        data = a.bind([{"id": i, "body": text} for i, text in enumerate(texts, 1)], fields=["body"])
        config = a.AnonymizerConfig(
            detect=_DETECT,
            rewrite=a.Rewrite(use_combined_graph=combined, max_repair_iterations=1),
            emit_telemetry=False,
        )
        return sdk.run(data=data, config=config), calls

    return start


def _reasons(result: a.BoundResult, row: int) -> list[tuple[str, str, str]]:
    return [(r.check, r.code, r.cause) for r in result.field(row, "body").outcome.reasons]


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("leak_first", [False, True])
def test_a_crossing_card_and_email_is_withheld_and_its_sibling_released(
    run: Any, combined: bool, leak_first: bool
) -> None:
    """``leak_first`` sends the first draft to repair: the repaired draft passes every privacy answer and is still
    withheld, because no rewrite can show the card's uncovered digits were removed."""
    result, calls = run([_CROSSING, _SIBLING], combined=combined, leak_first=leak_first)

    assert result.released == {2: {"body": "Syn8ae10d met a colleague."}}
    assert _reasons(result, 1) == [("admitted_matches_covered", "failed", "uncovered_admitted_match")]
    assert not result.field(1, "body").outcome.available
    assert result.field(2, "body").outcome.qualification == "met"
    assert len(calls.get("repair", [])) == int(leak_first)
    assert len(result.field(1, "body").rounds) == 1 + leak_first


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize(
    ("source", "released"),
    [
        (_DISJOINT, "Syn8ae10d pays with 0000 0000 0000 0000 and writes from user@example.org today."),
        (_NESTED, "Syn8ae10d opened https://example.org/page today."),
    ],
    ids=["disjoint", "nested"],
)
def test_matches_that_do_not_cross_are_rewritten_as_before(
    run: Any, combined: bool, source: str, released: str
) -> None:
    result, _ = run([source, _SIBLING], combined=combined)

    assert _reasons(result, 1) == []
    assert result.released == {1: {"body": released}, 2: {"body": "Syn8ae10d met a colleague."}}
    assert _reasons(result, 1) == []
