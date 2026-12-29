# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Final release checks and local conflicts across Records."""

import re

import pytest

import anonymizer as a
from anonymizer import graph as g
from examples.graph_sdk.bound_workflows import exclude_declared_values

NAMES = a.Detect(entity_labels=["first_name"], builtin_regexes=False)


def _detect(field: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
    return tuple(a.DetectedSpan(*m.span(), "first_name", m.group()) for m in re.finditer("Alice", field.text))


def test_declared_policy_catches_missed_names_and_missing_evidence() -> None:
    sdk = a.Anonymizer()
    data = a.bind(
        [
            {"id": 7, "subject": "Alice", "body": "MAYA met Maya."},
            {"id": "7", "subject": "Alice", "body": "Done."},
            {"id": 8, "subject": "OK", "body": "Done."},
            {"id": 9, "subject": "OK", "body": "Maya."},
        ],
        fields=["subject", "body"],
    )
    plan = data.detect(NAMES, detector=_detect).replace(a.Redact())
    stock = sdk.stock(plan)
    assert sdk.execute(stock).released[7]["body"] == "MAYA met Maya."
    policy = exclude_declared_values(data, {7: ("maya",), "7": ("Alice",), 9: ()})
    checked = stock.verify(policy)
    assert "declared_values_absent" in checked.inspect().requires
    result = sdk.execute(checked)
    assert set(result.released) == {"7", 9}
    assert "Alice" not in result.released["7"]["subject"]
    assert result.released[9]["body"] == "Maya."


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("hold", ["neither", "met", "left", "both"])
def test_safe_primary_survives_only_if_delivered(reverse: bool, hold: str) -> None:
    sdk = a.Anonymizer()
    session = g.Session(stable_replacements=True)
    strategy = a.Substitute(consistency="session")
    calls: list[str] = []
    checks: list[str] = []

    def propose(request: a.Proposal) -> dict[str, str]:
        calls.extend(entry.value for entry in request.entries)
        return {entry.alias: "Maya" for entry in request.entries}

    def check(text: str, assess: g.Assessor) -> g.Assessment:
        checks.append(text)
        return assess(hold != "both" and hold not in text)

    rows = [{"id": 1, "body": "Alice met Maya."}, {"id": 2, "body": "Alice left."}]
    data = a.bind(rows[::-1] if reverse else rows, fields=["body"])
    plan = data.detect(NAMES, detector=_detect).replace(strategy, proposer=propose)
    workflow = sdk.stock(plan).verify(g.Operation.verifier("gate", check, checks=("allowed",), subject=(g.TEXT,)))
    result = sdk.execute(workflow, session=session)
    assert calls == ["Alice"]
    assert len(checks) == 2
    assert (1 in result.released) == (hold not in ("met", "both"))
    if 1 in result.released:
        assert result.released[1]["body"].startswith("[SUBSTITUTE_")
        assert result.field(1, "body").substitutions[0].scope == "local"
    primary = hold not in ("left", "both")
    assert (2 in result.released) == primary
    if primary:
        assert result.released[2]["body"] == "Maya left."
    restored = g.Session.restore(g.SessionSnapshot.from_bytes(session.snapshot().to_bytes()))
    assert restored.size == int(primary)
    later = a.bind([{"id": 3, "body": "Alice returned."}], fields=["body"])
    calls.clear()
    sdk.execute(later.detect(NAMES, detector=_detect).replace(strategy, proposer=propose), session=restored)
    assert calls == ([] if primary else ["Alice"])


def test_collision_in_every_record_keeps_pool_fallback() -> None:
    sdk = a.Anonymizer()
    session = g.Session(stable_replacements=True)
    strategy = a.Substitute(consistency="session", fallback_pool={"first_name": ("Nina",)})
    data = a.bind([{"id": 1, "body": "Alice met Maya."}, {"id": 2, "body": "Maya saw Alice."}], fields=["body"])

    def propose(request: a.Proposal) -> dict[str, str]:
        return {entry.alias: "Maya" for entry in request.entries}

    result = sdk.execute(data.detect(NAMES, detector=_detect).replace(strategy, proposer=propose), session=session)
    assert result.released == {1: {"body": "Nina met Maya."}, 2: {"body": "Maya saw Nina."}}
    assert session.size == 1
