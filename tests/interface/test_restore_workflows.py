# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the public restore example with local callbacks and real stock checks."""

from __future__ import annotations

import pytest

import anonymizer as a
from anonymizer import graph as g
from examples.graph_sdk import restore_workflows as app


def test_only_released_assignments_reach_the_next_batch() -> None:
    sdk = a.Anonymizer()
    session = g.Session(stable_replacements=True)
    data = a.bind([{"id": 1, "note": "Ava called."}, {"id": 2, "note": "Leo asked about OR-19."}], fields=["note"])
    requested = []

    def offer(request: a.Proposal) -> dict[str, str]:
        requested.extend(entry.value for entry in request.entries)
        return app.offer_names(request)

    first = app.protect_batch(sdk, data, session, proposer=offer)
    assert sorted(requested) == ["Ava", "Leo"]
    assert first.released == {1: {"note": "Nora called."}}
    assert first.field(2, "note").outcome.qualification == "not_met"
    assert first.session_changes and first.session_changes.added == 1

    saved = session.snapshot().to_bytes()
    restored = g.Session.restore(g.SessionSnapshot.from_bytes(saved))
    assert restored.size == 1
    more = a.bind([{"id": 3, "note": "Ava called Leo."}], fields=["note"])
    requested.clear()
    second = app.protect_batch(sdk, more, restored, proposer=offer)
    assert requested == ["Leo"]
    assert second.released == {3: {"note": "Nora called Iris."}}
    assert second.session_changes and (second.session_changes.reused, second.session_changes.added) == (1, 1)
    assert restored.size == 2
    assert session.snapshot().to_bytes() == saved


def test_fresh_bound_input_requires_fresh_detection() -> None:
    sdk = a.Anonymizer()
    policy = a.Detect(entity_labels=["first_name"], builtin_regexes=False)
    rows = [{"id": 1, "note": "Ava called."}]
    calls = 0

    def detect(field: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        nonlocal calls
        calls += 1
        return app.find_names(field)

    original = a.bind(rows, fields=["note"]).detect(policy, detector=detect)
    recipe = sdk.stock(original.replace(a.Redact()))
    recipe.inspect()
    assert calls == 0
    observed = sdk.execute(original)
    assert calls == 1
    rebound = a.bind(rows, fields=["note"]).detect(policy, detector=detect)
    with pytest.raises(a.InvalidConfigError):
        sdk.execute(rebound.replace(a.Redact()), observation=observed)
    assert sdk.execute(recipe, observation=observed).released == {1: {"note": "[REDACTED_FIRST_NAME] called."}}
    assert calls == 1


def test_truncated_snapshot_is_rejected() -> None:
    saved = g.Session(stable_replacements=True).snapshot().to_bytes()
    with pytest.raises(g.GraphRejection, match="snapshot_incompatible"):
        g.SessionSnapshot.from_bytes(saved[:-1])


def test_previous_split_name_is_refused_after_restore() -> None:
    sdk = a.Anonymizer()
    policy = a.Detect(entity_labels=["first_name", "last_name"], builtin_regexes=False)

    def detect(field: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        if field.text == "Ava Stone":
            return a.DetectedSpan(0, 3, "first_name", "Ava"), a.DetectedSpan(4, 9, "last_name", "Stone")
        return app.find_names(field)

    def offer(request: a.Proposal) -> dict[str, str]:
        choices = {"Ava": "Nora", "Stone": "Silver", "Leo": "AVA STONE"}
        return {entry.alias: choices[entry.value] for entry in request.entries}

    def replace(name: str, session: g.Session) -> a.BoundResult:
        data = a.bind([{"id": 1, "note": name}], fields=["note"])
        plan = data.detect(policy, detector=detect).replace(a.Substitute(consistency="session"), proposer=offer)
        return sdk.execute(plan, session=session)

    original = g.Session(stable_replacements=True)
    assert replace("Ava Stone", original).released == {1: {"note": "Nora Silver"}}
    saved = original.snapshot().to_bytes()
    restored = g.Session.restore(g.SessionSnapshot.from_bytes(saved))
    second = replace("Leo", restored)
    assert second.released == {1: {"note": "[SUBSTITUTE_FIRST_NAME_1]"}}
    assert second.field(1, "note").substitutions[0].basis == "placeholder"
