# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record-level baseline: two tickets of subject and body through a scripted generator and one required check.

Each test is labelled ``current`` (behaviour at this revision) or ``proposed`` (an expectation a later change
must meet; strict xfail until then). The observer reads only supported result accessors.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from anonymizer.engine.graph_core.authoring import Datum, GraphScope, Operation, ProtectionGraph, Requests, Workflow
from anonymizer.engine.graph_core.execution import ProtectionResult, prepare, protect
from anonymizer.engine.graph_core.observe import report_requests

FIELDS = ("A.subject", "A.body", "B.subject", "B.body")
CHECK = Operation.verifier(
    "check", lambda text, assess: assess("bad" not in text), checks=("check",), subject=("text",)
)


@dataclass
class Backend:
    """Scripted replies keyed to their request; ``order`` and ``missing`` vary only the transport."""

    order: str = "in_order"
    missing: frozenset[str] = frozenset()
    reply: dict[str, str] = field(default_factory=dict)
    planned: list[tuple[str, ...]] = field(default_factory=list)
    observed: list[tuple[str, ...]] = field(default_factory=list)

    def generate(self, text: tuple[str, ...]) -> list[object]:
        keys = tuple(t.split(":", 1)[0] for t in text)
        self.planned.append(keys)
        replies = [(k, self.reply.get(k, f"{k}: rewritten")) for k in keys if k not in self.missing]
        if self.order == "reversed":
            replies.reverse()
        self.observed.append(tuple(k for k, _ in replies))
        report_requests(len(replies))
        by_key = dict(replies)
        return [by_key[k] if k in by_key else LookupError("no reply") for k in keys]


def _run(backend: Backend) -> tuple[ProtectionResult, dict[str, Datum]]:
    scope = GraphScope()
    ts = {name: scope.datum(f"{name}: source") for name in FIELDS}
    graph = ProtectionGraph(
        scope,
        tuple(ts.values()),
        records=(scope.record((ts["A.subject"], ts["A.body"])), scope.record((ts["B.subject"], ts["B.body"]))),
    )
    generate = Operation.phase_scoped("generate", backend.generate, requests=Requests.unknown())
    return protect(prepare(graph, Workflow("w", (generate, CHECK), requires=("check",)))), ts


def _observe(result: ProtectionResult, ts: dict[str, Datum]) -> dict[str, tuple]:
    """Per field: release state, candidate, last reason, blocking members."""
    names = {t: n for n, t in ts.items()}
    facts = {}
    for name, t in ts.items():
        o = result.outcome(t)
        state = (
            "released"
            if o.protected
            else "qualified_withheld"
            if o.qualification == "met"
            else o.terminal
            if o.terminal != "success"
            else "not_qualified"
        )
        candidate = result.value(t, producer="generate")
        facts[name] = (state, candidate, o.reason, tuple(names[w] for w in o.withheld_by))
    return facts


# current
@pytest.mark.parametrize("order", ["in_order", "reversed"])
def test_each_reply_attaches_to_its_own_field_whatever_its_order(order: str) -> None:
    backend = Backend(order=order)
    result, ts = _run(backend)
    assert _observe(result, ts) == {n: ("released", f"{n}: rewritten", "", ()) for n in FIELDS}
    # The old boundary: one whole-set call over every field of both Records.
    assert backend.planned == [FIELDS]
    assert sorted(backend.observed[0]) == sorted(FIELDS)
    assert result.summary().observed[-1][1].value == 4


# current: the released and the qualified-and-withheld field differ only in the release bit
def test_a_missing_reply_fails_its_field_and_withholds_its_record_mate() -> None:
    backend = Backend(order="reversed", missing=frozenset({"B.body"}))
    result, ts = _run(backend)
    facts = _observe(result, ts)
    assert facts["A.subject"] == ("released", "A.subject: rewritten", "", ())
    assert facts["A.body"] == ("released", "A.body: rewritten", "", ())
    assert facts["B.subject"] == ("qualified_withheld", "B.subject: rewritten", "withheld", ("B.body",))
    assert facts["B.body"][0] == "failed"
    assert facts["B.body"][1] is None
    assert backend.planned == [FIELDS]
    assert backend.observed == [("B.subject", "A.body", "A.subject")]
    assert result.summary().observed[-1][1].value == 3


# current: a failing check, not a transport fault, withholds the same way
def test_a_failed_check_withholds_its_record_mate() -> None:
    result, ts = _run(Backend(reply={"B.body": "B.body: bad"}))
    facts = _observe(result, ts)
    assert [facts[n][0] for n in FIELDS] == ["released", "released", "qualified_withheld", "not_qualified"]
    assert facts["B.subject"][3] == ("B.body",)


# proposed (M15): group readiness dispatches a Record's fields without waiting on another Record
@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="proposed: M15 binds declared Records and group readiness"
)
def test_proposed_no_generator_call_mixes_two_records() -> None:
    backend = Backend()
    _run(backend)
    assert all(len({k.split(".")[0] for k in call}) == 1 for call in backend.planned)
