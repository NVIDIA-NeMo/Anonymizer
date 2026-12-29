# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check verdicts and operation execution are independent, including on interrupted review."""

from __future__ import annotations

import pytest

import anonymizer as a
from anonymizer import graph as g


def _approve(text: str, assess: g.Assessor) -> g.Assessment:
    return assess(True)


@pytest.mark.parametrize("timeout", [True, False])
def test_reviewer_outage_and_denial_release_the_same_records_with_distinct_evidence(timeout: bool) -> None:
    sdk = a.Anonymizer()
    data = a.bind([{"id": 1, "x": "OK", "y": "ticket"}, {"id": 2, "x": "OK", "y": "OK"}], fields=["x", "y"])

    def review(text: str, assess: g.Assessor) -> g.Assessment:
        if text != "ticket":
            return assess(True)
        if timeout:
            raise TimeoutError("private message")
        return assess(False, "review_denied")

    detect = data.detect(a.Detect(), detector=lambda field: ())
    plan = (
        sdk.stock(detect.replace(a.Redact()))
        .verify(g.Operation.verifier("review", review, subject=(g.TEXT,), checks=("policy", "export")))
        .verify(g.Operation.verifier("next", _approve, subject=(g.TEXT,), checks=("last",)))
    )
    result = sdk.execute(plan)
    assert set(result.released) == {2}
    assert result.field(1, "x").reason == "withheld"
    body = result.field(1, "y")
    assert body.reason == ("raised" if timeout else "failed")
    checks = {item.check: item for item in body.checks}
    assert checks["replacements_applied"].status == "passed"
    for name in ("policy", "export"):
        assert (checks[name].status, checks[name].cause) == (
            ("raised", "TimeoutError") if timeout else ("failed", "review_denied")
        )
    assert checks["last"].status == ("unavailable" if timeout else "passed")
    assert "private message" not in repr(body.checks)
    assert all(isinstance(item, g.Attempt) for item in result.attempts)
    attempts = {item.operation: item for item in result.attempts if item.target == data.datum(1, "y")}
    assert attempts["review"].status == ("failed" if timeout else "succeeded")
    assert attempts["review"].reason == ("raised" if timeout else "")
    assert ("next" in attempts) == (not timeout)
    assert sum(item.operation == "detect" for item in result.attempts) == 4


@pytest.mark.parametrize(("decision", "expected"), [(False, "failed"), (None, "could_not_assess"), (True, "passed")])
def test_earlier_verdict_survives_a_later_exception(decision: bool | None, expected: str) -> None:
    sdk = a.Anonymizer()
    data = a.bind([{"id": 1, "x": "example"}], fields=["x"])

    def review(text: str, assess: g.Assessor) -> g.Assessment:
        return assess(decision, "first")

    def outage(text: str, assess: g.Assessor) -> g.Assessment:
        raise RuntimeError("private message")

    plan = sdk.stock(data.detect(a.Detect(), detector=lambda field: ()).replace(a.Redact()))
    for name, fn in (("policy", review), ("export", outage)):
        plan = plan.verify(g.Operation.verifier(name, fn, subject=(g.TEXT,), checks=(name,)))
    result = sdk.execute(plan)
    checks = {item.check: item for item in result.field(1, "x").checks}
    assert not result.released
    assert checks["policy"].status == expected
    assert checks["policy"].cause == ("" if decision else "first")
    assert checks["export"].status == "raised" and checks["export"].cause == "RuntimeError"


def test_assessment_keeps_dispatched_operation_evidence_without_verdicts_or_protection() -> None:
    sdk = a.Anonymizer()
    data = a.bind([{"id": 1, "x": "example"}], fields=["x"])
    detect = data.detect(a.Detect(), detector=lambda field: ())
    observation = sdk.execute(detect)
    plan = detect.assess(lambda field: len(field.mentions))
    result = sdk.execute(plan, observation=observation)
    assert not result.released and not result.field(1, "x").checks
    assert [(a.operation, a.status) for a in result.attempts] == [("detect", "succeeded"), ("assess", "succeeded")]
    again = sdk.execute(plan, observation=observation)
    assert {a.ref for a in result.attempts}.isdisjoint(a.ref for a in again.attempts)
