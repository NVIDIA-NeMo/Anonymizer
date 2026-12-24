# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Invocation-local field diagnostics and cooperative cancellation at extension boundaries."""

from __future__ import annotations

import pickle
from dataclasses import replace
from typing import get_type_hints

import pytest

import anonymizer as a
from anonymizer import graph as g
from anonymizer.engine.graph_core.kernel import run_in_frame
from anonymizer.interface.errors import AnonymizerWorkflowError
from anonymizer.interface.observation import ObservedField

_POLICY = a.Detect(entity_labels=["first_name"], builtin_regexes=False)


def _fields() -> a.BoundInput:
    return a.bind([{"id": i, "body": text} for i, text in enumerate(("Alice", "Bob", "Charlie"))], fields=["body"])


def _detect(view: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
    return (a.DetectedSpan(0, len(view.text), "first_name", view.text),)


def test_field_reads_are_local_to_the_result_and_resolve_public_annotations() -> None:
    assert ObservedField is a.ObservedField
    assert get_type_hints(a.AssessmentInput)["_observation"] == a.ObservedField | None
    sdk = a.Anonymizer()
    plan = _fields().detect(_POLICY, detector=_detect)
    observed = sdk.execute(plan)
    result = sdk.execute(plan.replace(a.Redact()), observation=observed)
    body = result.field(0, "body")
    assert body.occurrences is body.occurrences
    assert body.occurrences[0].edit == body.edits[0]
    assert replace(body, edits=()).occurrences[0].edit is None
    restored = pickle.loads(pickle.dumps(result))
    assert restored.field(0, "body").occurrences == body.occurrences
    other = sdk.execute(plan.replace(a.Redact()), observation=observed)
    assert other.field(0, "body").occurrences is not body.occurrences


@pytest.mark.parametrize("boundary", ["observe", "detect", "propose", "assess", "retry"])
@pytest.mark.parametrize("at", [1, 3])
def test_cancellation_stops_all_later_callbacks_and_preserves_the_session(boundary: str, at: int) -> None:
    token = g.CancelToken()
    memory = g.Session(stable_replacements=True)
    initial = memory.snapshot().to_bytes()
    sdk = a.Anonymizer()
    stopped: list[str] = []
    calls = 0

    def check(stage: str) -> None:
        nonlocal calls
        if token.cancelled:
            stopped.append(stage)
        if stage == boundary:
            calls += 1
            if calls == at:
                token.cancel()

    def detect(view: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        check("observe" if boundary == "observe" else "detect")
        return _detect(view)

    def propose(request: a.Proposal) -> dict[str, str]:
        check("propose")
        if boundary == "retry":
            if request.attempt == 0:
                return {}
            check("retry")
        return {e.alias: {"Alice": "Dora", "Bob": "Ned", "Charlie": "Henry"}[e.value] for e in request.entries}

    plan = _fields().detect(_POLICY, detector=detect)

    def run() -> object:
        if boundary == "observe":
            return sdk.execute(plan)
        if boundary == "assess":
            return sdk.execute(plan.assess(lambda _: check("assess")))
        return sdk.execute(plan.replace(a.Substitute(consistency="session"), proposer=propose), session=memory)

    with pytest.raises(AnonymizerWorkflowError, match="cancelled"):
        run_in_frame(run, token=token)
    assert calls == at and not stopped
    assert memory.snapshot().to_bytes() == initial


def test_cancelled_empty_trace_cannot_yield_or_replay_an_observation() -> None:
    token = g.CancelToken()
    sdk = a.Anonymizer()
    plan = a.bind_traces([[""]], select=[()]).detect(_POLICY)
    observed = sdk.execute(plan)
    token.cancel()
    with pytest.raises(AnonymizerWorkflowError, match="cancelled"):
        run_in_frame(sdk.execute, plan, token=token)
    with pytest.raises(AnonymizerWorkflowError, match="cancelled"):
        run_in_frame(sdk.execute, plan.replace(a.Redact()), observation=observed, token=token)
