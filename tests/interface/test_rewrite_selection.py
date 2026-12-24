# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare actual releases. Neither skipped alternatives nor earlier drafts supply text."""

from __future__ import annotations

import json
from copy import copy
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import anonymizer as a
from tests.interface import test_rewrite_overlap_route as route

_DETECT = a.Detect(entity_labels=["first_name"], builtin_regexes=False)


def _empty(view: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
    return ()


def _person(view: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
    return (a.DetectedSpan(0, 11, "first_name", view.text[:11]),)


def test_compare_complete_exports_after_review_and_repair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, list[str]] = {}

    def client(*args: Any, **kwargs: Any) -> route._Client:
        return route._Client(calls)

    monkeypatch.setattr(route.client_factory, "create_model_client", client)
    monkeypatch.setitem(
        route._REPLIES,
        "privacy",
        json.dumps({"answers": [{"id": 1, "answer": "no", "reason": "Absent.", "confidence": 0.9, "evidence": []}]}),
    )
    sdk = a.Anonymizer(
        model_providers=route._PROVIDERS,
        artifact_path=tmp_path,
        data_designer_run_config=a.RunConfig(otel_metrics_port=None),
    )
    source = "Alice Smith met Dr. Maya Bailey. The café sent five five boxes."
    data = a.bind([{"id": 1, "body": source}], fields=["body"])

    def run(text: str, *, combined: bool = False, repair: bool = False, stock: bool = False) -> a.BoundResult:
        monkeypatch.setitem(route._REPLIES, "rewriter", json.dumps({"rewritten_text": text}))
        config = a.AnonymizerConfig(
            detect=_DETECT,
            rewrite=a.Rewrite(
                use_combined_graph=combined,
                max_repair_iterations=int(repair),
                evaluator=None if stock else a.check_source_names,
                repair=a.mask_source_names if repair else None,
            ),
        )
        return sdk.run(data=data, config=config, detector=_person)

    leak = "Met Dr. Maya Bailey. The CAFE\u0301 sent five five boxes."
    denied = run(leak)
    repaired = run(leak, combined=True, repair=True)
    padded = run("Met Dr. The café sent five boxes. Additional information was added.")
    stock = run(leak, stock=True)
    assert not denied.released and stock.released and repaired.released and padded.released
    before = {key: len(value) for key, value in calls.items()}
    alternatives = [denied, padded, repaired]
    floor = len(repaired.released[1]["body"])
    result = a.compare_rewrites(data, alternatives, minimum_characters=floor)
    assert result.index == 2 and result.minimum_characters == floor
    held, longer, selected = result.candidates
    assert held == a.RewriteScore("withheld")
    assert (longer.missing_words, longer.added_words) == (1, 4)
    assert (selected.characters, selected.missing_words, selected.added_words) == (floor, 0, 0)
    assert selected.revisions == (1,) and selected.needs_human_review is not None
    above = a.compare_rewrites(data, [denied, repaired], minimum_characters=floor + 1)
    assert above.index is None and above.candidates[1].status == "below_floor"
    with pytest.raises(a.InvalidInputError):
        a.compare_rewrites(data, [stock, repaired], minimum_characters=1)
    assert before == {key: len(value) for key, value in calls.items()}


def test_no_cross_result_or_cross_binding_projection() -> None:
    sdk = a.Anonymizer()
    rows = [{"id": 1, "a": "first", "b": "second"}]
    data = a.bind(rows, fields=["a", "b"])
    selected = "first"

    def evaluate(view: a.RewriteReview) -> a.RewriteFinding:
        return view.finding(view.candidate != selected)

    plan = data.detect(_DETECT, detector=_empty).rewrite(a.Rewrite(evaluator=evaluate))
    first = sdk.execute(plan)
    selected = "second"
    second = sdk.execute(plan)
    assert not first.released and not second.released
    assert a.compare_rewrites(data, [first, second], minimum_characters=1).index is None
    selected = "neither"
    full = sdk.execute(plan)
    choices = [full, sdk.execute(plan)]
    assert a.compare_rewrites(data, choices, minimum_characters=1).index == 0
    with pytest.raises(a.InvalidInputError):
        a.compare_rewrites(a.bind(rows, fields=["a", "b"]), choices, minimum_characters=1)
    for invalid in (replace(full), copy(full), sdk.execute(data.detect(_DETECT, detector=_empty).replace(a.Redact()))):
        with pytest.raises(a.InvalidInputError):
            a.compare_rewrites(data, [full, invalid], minimum_characters=1)
    full.released[1]["a"] = "tampered"
    with pytest.raises(a.InvalidInputError):
        a.compare_rewrites(data, choices, minimum_characters=1)


@pytest.mark.parametrize("floor", [0, -1, 1.0, True, "10"])
def test_require_a_caller_supplied_positive_floor(floor: Any) -> None:
    sdk = a.Anonymizer()
    data = a.bind([{"id": 1, "body": "first"}], fields=["body"])
    item = sdk.execute(data.detect(_DETECT, detector=_empty).rewrite(a.Rewrite()))
    with pytest.raises(a.InvalidInputError, match="minimum_characters"):
        a.compare_rewrites(data, [item, item], minimum_characters=floor)


def test_plain_comparison_does_not_consume_the_optional_email_budget() -> None:
    data = a.bind([{"id": 1, "body": "a@north.example " * 10_001}], fields=["body"])
    sdk = a.Anonymizer()
    plan = data.detect(_DETECT, detector=_empty).rewrite(a.Rewrite())
    first, second = sdk.execute(plan), sdk.execute(plan)
    assert a.compare_rewrites(data, [first, second], minimum_characters=1).index == 0
