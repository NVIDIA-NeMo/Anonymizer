# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Only a delivered candidate may publish stable assignments."""

from unittest.mock import patch

import pytest

import anonymizer as a
from anonymizer import graph as g
from anonymizer.engine.graph_core.session import SessionChanges


def _detect(field: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
    return (a.DetectedSpan(0, len(field.text), "first_name", field.text),)


def _propose(request: a.Proposal) -> dict[str, str]:
    names = {"Alice": "Maya", "Bob": "Ivan", "Carol": "Lena"}
    return {entry.alias: names[entry.value] for entry in request.entries}


@pytest.mark.parametrize("hold", [True, False])
def test_acceptance_follows_verification_and_group_delivery(hold: bool) -> None:
    events: list[str] = []
    accept = g.Session._accept

    def record(owner: g.Session, decisions: list[tuple[g.Decision, str]]) -> SessionChanges:
        events.extend(d.value for d, _ in decisions)
        return accept(owner, decisions)

    def verify(text: str, assess: g.Assessor) -> g.Assessment:
        events.append("check")
        return assess(not hold or text != "Ivan")

    sdk = a.Anonymizer()
    data = a.bind(
        [{"id": 1, "a": "Alice", "b": "Bob"}, {"id": 2, "a": "Alice", "b": "Carol"}],
        fields=["a", "b"],
    )
    stage = data.detect(a.Detect(entity_labels=["first_name"], builtin_regexes=False), detector=_detect)
    plan = stage.replace(a.Substitute(consistency="session"), proposer=_propose)
    checked = sdk.stock(plan).verify(g.Operation.verifier("review", verify, checks=("approved",), subject=(g.TEXT,)))
    session = g.Session(stable_replacements=True)
    with patch.object(g.Session, "_accept", record):
        result = sdk.execute(checked, session=session)
    assert events == ["check"] * 4 + (["Maya", "Lena"] if hold else ["Maya", "Ivan", "Lena"])
    assert set(result.released) == ({2} if hold else {1, 2})
    restored = g.Session.restore(g.SessionSnapshot.from_bytes(session.snapshot().to_bytes()))
    assert restored.size == (2 if hold else 3)
