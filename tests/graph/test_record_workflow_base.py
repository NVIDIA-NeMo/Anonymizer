# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record-level baseline: two tickets of subject and body through a scripted generator and one required check.

Each test is labelled ``current`` (behaviour at this revision) or ``proposed`` (an expectation a later change
must meet; strict xfail until then). The observer reads only supported result accessors.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from anonymizer.engine.graph_core.authoring import Datum, GraphScope, Operation, ProtectionGraph, Requests
from anonymizer.engine.graph_core.execution import ProtectionResult, TargetOutcome
from anonymizer.engine.graph_core.observe import report_requests
from tests.graph.helpers import Recorder, run

FIELDS = ("A.subject", "A.body", "B.subject", "B.body")


@dataclass(frozen=True)
class FieldFacts:
    """What the result says about one field."""

    state: str
    candidate: str | None
    reason: str = ""
    blocking: tuple[str, ...] = ()


@dataclass
class Backend:
    """Scripted responses keyed to their request; ``missing`` drops responses from the transport."""

    missing: frozenset[str] = frozenset()
    response: dict[str, str] = field(default_factory=dict)
    planned: list[tuple[str, ...]] = field(default_factory=list)
    observed: list[tuple[str, ...]] = field(default_factory=list)

    def generate(self, text: tuple[str, ...]) -> list[object]:
        keys = tuple(t.split(":", 1)[0] for t in text)
        self.planned.append(keys)
        responses = [(k, self.response.get(k, f"{k}: rewritten")) for k in keys if k not in self.missing]
        self.observed.append(tuple(k for k, _ in responses))
        report_requests(len(responses))
        by_key = dict(responses)
        return [by_key[k] if k in by_key else LookupError("no response") for k in keys]


def _run(backend: Backend) -> tuple[ProtectionResult, dict[str, Datum]]:
    scope = GraphScope()
    ts = {name: scope.datum(f"{name}: source") for name in FIELDS}
    graph = ProtectionGraph(
        scope,
        tuple(ts.values()),
        records=(scope.record((ts["A.subject"], ts["A.body"])), scope.record((ts["B.subject"], ts["B.body"]))),
    )
    generate = Operation.phase_scoped("generate", backend.generate, requests=Requests.unknown())
    return run(graph, generate, Recorder().verifier("check", needle="bad")), ts


def _state(outcome: TargetOutcome) -> str:
    """Released, qualified but withheld, a failed terminal, or not qualified."""
    if outcome.protected:
        return "released"
    if outcome.qualification == "met":
        return "qualified_withheld"
    if outcome.terminal != "success":
        return outcome.terminal
    return "not_qualified"


def _observe(result: ProtectionResult, ts: dict[str, Datum]) -> dict[str, FieldFacts]:
    names = {t: n for n, t in ts.items()}
    facts = {}
    for name, t in ts.items():
        o = result.outcome(t)
        candidate = result.value(t, producer="generate")
        facts[name] = FieldFacts(_state(o), candidate, o.reason, tuple(names[w] for w in o.withheld_by))
    return facts


def _requests(result: ProtectionResult) -> int | None:
    return dict(result.summary().observed)["requests"].value


# current; checking correspondence for out-of-order responses in the product is a later change
def test_each_response_attaches_to_its_own_field() -> None:
    backend = Backend()
    result, ts = _run(backend)
    assert _observe(result, ts) == {n: FieldFacts("released", f"{n}: rewritten") for n in FIELDS}
    # The old boundary: one whole-set call over every field of both Records.
    assert backend.planned == [FIELDS]
    assert backend.observed == [FIELDS]
    assert _requests(result) == 4


# current: the released and the qualified-and-withheld field differ only in the release bit
def test_a_missing_response_fails_its_field_and_withholds_its_record_mate() -> None:
    backend = Backend(missing=frozenset({"B.body"}))
    result, ts = _run(backend)
    facts = _observe(result, ts)
    assert facts["A.subject"] == FieldFacts("released", "A.subject: rewritten")
    assert facts["A.body"] == FieldFacts("released", "A.body: rewritten")
    assert facts["B.subject"] == FieldFacts("qualified_withheld", "B.subject: rewritten", "withheld", ("B.body",))
    assert facts["B.body"].state == "failed"
    assert facts["B.body"].candidate is None
    assert backend.planned == [FIELDS]
    assert backend.observed == [("A.subject", "A.body", "B.subject")]
    assert _requests(result) == 3


# current: a failing check, not a transport fault, withholds the same way
def test_a_failed_check_withholds_its_record_mate() -> None:
    result, ts = _run(Backend(response={"B.body": "B.body: bad"}))
    facts = _observe(result, ts)
    assert [facts[n].state for n in FIELDS] == ["released", "released", "qualified_withheld", "not_qualified"]
    assert facts["B.subject"].blocking == ("B.body",)


# proposed (a later change): group readiness dispatches a Record's fields without waiting on another Record
@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="proposed: a later change binds declared Records and group readiness"
)
def test_proposed_no_generator_call_mixes_two_records() -> None:
    backend = Backend()
    _run(backend)
    assert all(len({k.split(".")[0] for k in call}) == 1 for call in backend.planned)
