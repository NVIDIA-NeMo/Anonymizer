# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evidence a decision rests on must have a valid shape, and must not depend on the order a reply lists it in.

A field detector answers with a list or a tuple of spans; an empty one means nothing was found. Rewrite's quality
scores are advisory: a conflicting score lowers utility and asks for human review, and never withholds.
"""

from __future__ import annotations

import json
from array import array
from collections import UserList
from pathlib import Path
from typing import Any, cast

import pytest

import anonymizer as a
from tests.interface import test_rewrite_overlap_route as route

_SOURCE = "Alice Smith is the only captain. She sent crates."
_DRAFT = "The only captain sent crates."
_FIXED = "A worker sent crates."


def _person(view: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
    return (a.DetectedSpan(0, 11, "first_name", view.text[:11]),)


def _sdk(tmp_path: Path) -> a.Anonymizer:
    return a.Anonymizer(
        model_providers=route._PROVIDERS,
        artifact_path=tmp_path,
        data_designer_run_config=a.RunConfig(otel_metrics_port=None),
    )


def _spans_later() -> Any:
    yield a.DetectedSpan(0, 3, "first_name", "Ada")


@pytest.mark.parametrize(
    "answer",
    [{}, set(), "", b"", bytearray(), memoryview(b""), array("B"), frozenset(), {"error": "failed"}, None, 0],
    ids=repr,
)
@pytest.mark.parametrize("replace", [False, True])
def test_a_detector_answer_with_invalid_shape_is_refused(tmp_path: Path, answer: object, replace: bool) -> None:
    data = a.bind([{"id": "r", "note": "Ada"}], fields=["note"])
    plan = data.detect(
        a.Detect(entity_labels=["first_name"], builtin_regexes=False), detector=lambda view: cast(Any, answer)
    )

    with pytest.raises(a.InvalidDetectorResultError, match="must return a sequence of spans") as raised:
        _sdk(tmp_path).execute(plan.replace(a.Redact()) if replace else plan)
    assert "Ada" not in str(raised.value)


def test_a_detector_answer_that_is_an_iterator_is_refused(tmp_path: Path) -> None:
    data = a.bind([{"id": "r", "note": "Ada"}], fields=["note"])
    plan = data.detect(
        a.Detect(entity_labels=["first_name"], builtin_regexes=False), detector=lambda view: _spans_later()
    )

    with pytest.raises(a.InvalidDetectorResultError, match="must return a sequence of spans"):
        _sdk(tmp_path).execute(plan.replace(a.Redact()))


@pytest.mark.parametrize("answer", [[], (), UserList()], ids=["list", "tuple", "user-list"])
def test_an_empty_sequence_means_nothing_was_found(tmp_path: Path, answer: Any) -> None:
    sdk = _sdk(tmp_path)
    data = a.bind([{"id": "r", "note": "Ada"}], fields=["note"])
    plan = data.detect(a.Detect(entity_labels=["first_name"], builtin_regexes=False), detector=lambda view: answer)

    observation = sdk.execute(plan)
    field = observation.field("r", "note")
    assert (field.status, field.coverage) == ("answered_empty", "complete")
    assert sdk.execute(plan.replace(a.Redact())).released == {"r": {"note": "Ada"}}
    assert sdk.execute(plan.replace(a.Redact()), observation=observation).released == {"r": {"note": "Ada"}}


@pytest.mark.parametrize("shape", [list, tuple, UserList])
def test_a_sequence_of_spans_is_an_answer(tmp_path: Path, shape: Any) -> None:
    data = a.bind([{"id": "r", "note": "Ada"}], fields=["note"])
    spans = shape([a.DetectedSpan(0, 3, "first_name", "Ada")])
    plan = data.detect(a.Detect(entity_labels=["first_name"], builtin_regexes=False), detector=lambda view: spans)

    assert _sdk(tmp_path).execute(plan.replace(a.Redact())).released == {"r": {"note": "[REDACTED_FIRST_NAME]"}}


def _scores(*scores: float) -> str:
    return json.dumps({"per_item": [{"id": 1, "score": score, "reason": "Read both."} for score in scores]})


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize(
    ("scores", "review"),
    [((1.0, 0.0), True), ((0.0, 1.0), True), ((1.0, 1.0), False), ((1.0,), False), ((0.0,), True), ((), True)],
)
@pytest.mark.parametrize("repaired", [False, True])
def test_conflicting_quality_scores_ask_for_review_in_either_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    combined: bool,
    scores: tuple[float, ...],
    review: bool,
    repaired: bool,
) -> None:
    """``repaired`` puts the scores on the evaluation of a repaired candidate: the first draft is scored cleanly and
    leaks, so its evidence must not be what decides."""
    calls: dict[str, list[str]] = {}

    def privacy(prompt: str) -> str:
        leaks = repaired and "The only captain" in prompt
        answer = {"id": 1, "answer": "yes" if leaks else "no", "reason": "Role.", "confidence": 1.0, "evidence": []}
        return json.dumps({"answers": [answer]})

    def compare(prompt: str) -> str:
        return _scores(1.0) if repaired and len(calls["compare"]) == 1 else _scores(*scores)

    monkeypatch.setattr(route.client_factory, "create_model_client", lambda *args, **kwargs: route._Client(calls))
    monkeypatch.setitem(route._REPLIES, "rewriter", json.dumps({"rewritten_text": _DRAFT}))
    monkeypatch.setitem(route._REPLIES, "privacy", privacy)
    monkeypatch.setitem(route._REPLIES, "compare", compare)
    monkeypatch.setitem(route._REPLIES, "repair", json.dumps({"rewritten_text": _FIXED}))
    data = a.bind([{"id": 1, "body": _SOURCE}], fields=["body"])
    plan = data.detect(a.Detect(entity_labels=["first_name"], builtin_regexes=False), detector=_person).rewrite(
        a.Rewrite(use_combined_graph=combined, max_repair_iterations=1)
    )

    result = _sdk(tmp_path).execute(plan)

    # Advisory evidence: the Record is released whatever the scores say.
    assert result.released == {1: {"body": _FIXED if repaired else _DRAFT}}
    assert len(calls["compare"]) == len(calls["privacy"]) == 1 + repaired
    choice = a.compare_rewrites(data, [result, result], minimum_characters=1)
    assert [candidate.needs_human_review for candidate in choice.candidates] == [review, review]
