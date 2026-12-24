# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A Rewrite model can pass its own audit while repeating a name outside the detector inventory."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import anonymizer as a
from tests.interface import test_rewrite_overlap_route as route

_SOURCE = "Alice Smith filed a note. President\nAmara Davies spoke. See Flores v. Patel, 123 U.S. 456 (2012)."
_LEAK = "A note was filed. Amara spoke. See Flores v. Patel, 123 U.S. 456 (2012)."
_FIXED = "A note was filed. [***] spoke. See [***] v. [***], 123 U.S. 456 (2012)."


def _detect(view: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
    return (a.DetectedSpan(0, 11, "first_name", view.text[:11]),)


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("mode", ["stock", "withhold", "check_only", "repair"])
def test_independent_source_review_on_unasked_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, combined: bool, mode: str
) -> None:
    calls: dict[str, list[str]] = {}

    def client(*args: Any, **kwargs: Any) -> route._Client:
        return route._Client(calls)

    monkeypatch.setattr(route.client_factory, "create_model_client", client)
    monkeypatch.setitem(route._REPLIES, "rewriter", json.dumps({"rewritten_text": _LEAK}))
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
    cap = int(mode in {"check_only", "repair"})
    config = a.AnonymizerConfig(
        detect=a.Detect(entity_labels=["first_name"], builtin_regexes=False),
        rewrite=a.Rewrite(
            use_combined_graph=combined,
            max_repair_iterations=cap,
            evaluator=None if mode == "stock" else a.check_source_names,
            repair=None if mode in {"stock", "check_only"} else a.mask_source_names,
        ),
        emit_telemetry=False,
    )
    data = a.bind([{"id": 1, "body": _SOURCE}], fields=["body"])
    result = sdk.run(data=data, config=config, detector=_detect)
    field = result.field(1, "body")
    assert len(field.mentions) == 1
    assert len(calls["rewriter"]) == 1 and not calls.get("repair")
    assert len(calls["privacy"]) == 1 + int(mode == "repair")
    first = field.rounds[0]
    assert first.candidate == _LEAK and all(value is True for _, value in first.checks)
    if mode == "stock":
        assert result.released == {1: {"body": _LEAK}} and first.finding is None
        return
    assert first.finding_status == "fail" and first.finding is not None
    matches = first.finding.name_matches
    assert len(matches) == 3
    for pair in matches:
        source = pair.source_span
        candidate = pair.candidate_span
        assert _SOURCE[source.start : source.end] == _LEAK[candidate.start : candidate.end]
    if mode in {"withhold", "check_only"}:
        assert not result.released and not field.outcome.protected
        assert len(field.rounds) == 1 and first.attempts_left == cap
        return
    assert result.released == {1: {"body": _FIXED}}
    assert [(r.revision, r.attempts_left, r.finding_status) for r in field.rounds] == [(0, 1, "fail"), (1, 0, "pass")]
    assert field.rounds[1].candidate == _FIXED
