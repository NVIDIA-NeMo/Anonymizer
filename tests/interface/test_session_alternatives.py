# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise ordered alternatives across public Session calls and byte restoration."""

from __future__ import annotations

import pytest

import anonymizer as a
from anonymizer import graph as g


def _restored(history: g.Session) -> g.Session:
    return g.Session.restore(g.SessionSnapshot.from_bytes(history.snapshot().to_bytes()))


def test_same_spelling_two_subjects_keep_distinct_accepted_assignments_on_reordered_restore() -> None:
    sdk = a.Anonymizer()
    history = g.Session(stable_replacements=True)
    calls: list[str] = []

    def detect(field: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        return (a.DetectedSpan(0, 5, "first_name", field.text),)

    def propose(request: a.Proposal) -> dict[str, str]:
        calls.extend(e.value for e in request.entries)
        return {e.alias: "Maya" for e in request.entries}

    def execute(order: tuple[int, ...], session: g.Session) -> a.BoundResult:
        data = a.bind([{"id": i, "name": "Alice"} for i in order], fields=["name"])
        data = data.resolve(
            declarations=[g.Identity(data.datum(i, "name"), g.Span(0, 5), g.SubjectKey(str(i))) for i in order]
        )
        action = a.Substitute(consistency="session", fallback_pool={"first_name": ("Alice", "Maya", "Nina")})
        analysis = data.detect(a.Detect(entity_labels=["first_name"]), detector=detect)
        return sdk.execute(analysis.replace(action, proposer=propose), session=session)

    first = execute((1, 2), history)
    assert first.released == {1: {"name": "Maya"}, 2: {"name": "Nina"}}
    assert [(s.basis, s.scope) for field in first.fields for s in field.substitutions] == [
        ("proposal", "primary"),
        ("pool", "primary"),
    ]
    assert calls == ["Alice", "Alice"] and history.size == 2
    calls.clear()
    restored = _restored(history)
    again = execute((2, 1), restored)
    assert again.released == first.released and not calls
    for field in again.fields:
        (use,) = field.substitutions
        assert (use.mention, use.basis, use.scope) == (field.mentions[0], "held", "primary")
    assert restored.snapshot().to_bytes() == history.snapshot().to_bytes()


@pytest.mark.parametrize("reverse", [False, True])
def test_local_alternative_is_reserved_without_replacing_the_primary(reverse: bool) -> None:
    sdk = a.Anonymizer()
    calls: list[str] = []

    def detect(field: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        return (a.DetectedSpan(0, 6, "account_number", field.text[:6]),)

    def propose(request: a.Proposal) -> dict[str, str]:
        calls.extend(e.value for e in request.entries)
        return {e.alias: "ZY9911" if e.value == "QR3344" else "ZT7524" for e in request.entries}

    def run(history: g.Session, values: list[str]) -> a.BoundResult:
        data = a.bind([{"id": v, "body": v} for v in values], fields=["body"])
        config = a.AnonymizerConfig(
            detect=a.Detect(entity_labels=["account_number"]),
            replace=a.Substitute(
                consistency="session", fallback_pool={"account_number": ("ZY9911", "ZT7524", "NP2491")}
            ),
        )
        assert isinstance(config.replace, a.Substitute)
        return sdk.execute(
            data.detect(config.detect, detector=detect).replace(config.replace, proposer=propose), session=history
        )

    history = g.Session(stable_replacements=True)
    assert run(history, ["QR3344"]).released == {"QR3344": {"body": "ZY9911"}}
    calls.clear()
    current = _restored(history)
    values = ["QR3344", "QR3344 near ZY9911"]
    mixed = run(current, values[::-1] if reverse else values)
    assert mixed.released == {"QR3344": {"body": "ZY9911"}, "QR3344 near ZY9911": {"body": "ZT7524 near ZY9911"}}
    assert calls == ["QR3344"] and current.size == 1
    (primary,) = mixed.field("QR3344", "body").substitutions
    (local,) = mixed.field("QR3344 near ZY9911", "body").substitutions
    assert (primary.basis, primary.scope) == ("by_value", "primary")
    assert (local.basis, local.scope) == ("pool_fallback", "local")
    assert mixed.session_changes is not None and mixed.session_changes.fallbacks == 1

    # A local alternative cannot be allocated to a second customer after restore.
    calls.clear()
    again = run(_restored(current), ["QR3344", "BC2201"])
    assert calls == ["BC2201"]
    assert again.released == {"QR3344": {"body": "ZY9911"}, "BC2201": {"body": "NP2491"}}


def test_alternative_cannot_embed_an_original_identifier_from_a_restored_session() -> None:
    sdk = a.Anonymizer()
    history = g.Session(stable_replacements=True)

    def detect(field: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        return (a.DetectedSpan(0, len(field.text), "account_number", field.text),)

    def propose(request: a.Proposal) -> dict[str, str]:
        return {entry.alias: "ZY9911" if entry.value == "QR3344" else entry.value for entry in request.entries}

    def replace(value: str, session: g.Session) -> a.BoundResult:
        data = a.bind([{"id": 1, "body": value}], fields=["body"])
        strategy = a.Substitute(consistency="session", fallback_pool={"account_number": ("REF QR3344", "NP2491")})
        analysis = data.detect(a.Detect(entity_labels=["account_number"]), detector=detect)
        return sdk.execute(analysis.replace(strategy, proposer=propose), session=session)

    assert replace("QR3344", history).released == {1: {"body": "ZY9911"}}
    restored = _restored(history)
    result = replace("BC2201", restored)
    assert result.released == {1: {"body": "NP2491"}}
    (use,) = result.field(1, "body").substitutions
    assert (use.basis, use.scope) == ("pool", "primary")
