# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Repair: a bounded evaluate, decide and repair loop expanded per iteration, with evidence per visit."""

from __future__ import annotations

from typing import Any

import pytest

import anonymizer.graph as sdk
from anonymizer.engine.graph_core.authoring import (
    Assessment,
    Assessor,
    Branch,
    Limits,
    Operation,
    Repair,
    Requests,
    Workflow,
)
from anonymizer.engine.graph_core.execution import prepare, protect
from anonymizer.engine.graph_core.kernel import run_in_frame
from anonymizer.engine.graph_core.observe import report_requests
from anonymizer.engine.graph_core.public_kernel import CancelToken, register_kind
from tests.graph.helpers import graph, rejected

NAMES = ("Alice", "Bob", "Carol")
FINDINGS = sdk.OperationIO("findings", register_kind("test-findings", tuple))


class Calls:
    def __init__(self) -> None:
        self.log: list[tuple[str, Any]] = []

    def count(self, name: str) -> int:
        return sum(1 for n, _ in self.log if n == name)


def find(calls: Calls, name: str = "find") -> Operation:
    def fn(text: str) -> tuple[str, ...]:
        calls.log.append((name, text))
        report_requests(1)
        return tuple(n for n in NAMES if n in text)

    return Operation(name, fn, outputs=(FINDINGS,), requests=Requests.exact(1))


def clean(calls: Calls) -> Operation:
    def fn(text: str, assess: Assessor) -> Assessment:
        calls.log.append(("clean", text))
        return assess(not any(n in text for n in NAMES))

    return Operation.verifier("clean", fn, checks=("clean",), subject=(sdk.TEXT,))


def decide(calls: Calls, rule: Any = None) -> Operation:
    def fn(findings: tuple[str, ...]) -> str:
        calls.log.append(("decide", findings))
        return rule(findings) if rule else ("repair" if findings else "pass")

    return Operation("decide", fn, inputs=(FINDINGS,), outputs=(sdk.ARM,))


def redact_one(calls: Calls) -> Operation:
    def fn(text: str, findings: tuple[str, ...], remaining: int) -> str:
        calls.log.append(("redact", (text, remaining)))
        return text.replace(findings[0], "[X]") if findings else text

    return Operation("redact", fn, inputs=(sdk.TEXT, FINDINGS, sdk.REMAINING), requests=Requests.exact(2))


def loop(calls: Calls, n: int, *, rule: Any = None, evaluate: Any = None) -> Workflow:
    ev = evaluate or Workflow("ev", (find(calls), clean(calls)))
    r = Repair("fix", Workflow("body", (redact_one(calls),)), ev, decide(calls, rule), n, findings=FINDINGS)
    return Workflow("w", (r,), requires=("clean",))


def test_initial_pass_no_repair() -> None:
    calls = Calls()
    g, (a,) = graph("nobody here")
    result = protect(prepare(g, loop(calls, 2)))
    assert (calls.count("find"), calls.count("decide"), calls.count("redact")) == (1, 1, 0)
    assert result.protected == {a: "nobody here"}
    assert result.iterations(a) == {"fix": 0} and result.exhausted(a) == ()


def test_one_repair() -> None:
    calls = Calls()
    g, (a,) = graph("Alice wrote")
    result = protect(prepare(g, loop(calls, 3)))
    assert result.protected == {a: "[X] wrote"}
    assert result.iterations(a) == {"fix": 1}
    assert result.producer(a) == "fix/1/redact"
    assert ("redact", ("Alice wrote", 2)) in calls.log  # prior candidate and remaining bound
    assert [(x.operation, x.iteration) for x in result.attempts if x.operation.endswith("find")] == [
        ("fix/0/find", 0),
        ("fix/1/find", 1),
    ]


def test_repair_exhausted_withholds_only_on_failed_check() -> None:
    calls = Calls()
    g, (a,) = graph("Alice Bob Carol")
    result = protect(prepare(g, loop(calls, 1)))
    assert (calls.count("find"), calls.count("decide"), calls.count("redact")) == (2, 1, 1)
    assert result.exhausted(a) == ("fix",)
    assert result.content() == ((a, "[X] Bob Carol"),)  # the last candidate, never an earlier one
    assert [r.code for r in result.outcome(a).reasons] == ["failed"]


def test_repair_exhausted_with_passing_checks_releases() -> None:
    calls = Calls()
    g, (a,) = graph("Alice Bob")
    result = protect(prepare(g, loop(calls, 2)))
    assert result.exhausted(a) == ("fix",)
    assert result.protected == {a: "[X] [X]"}  # the bound is not a reason; earlier failed evidence does not count
    assert result.summary().exhausted == (("fix", 1),)
    assert result.summary().iterations == (("fix=2", 1),)


def test_limit_zero_evaluates_once() -> None:
    calls = Calls()
    g, (a,) = graph("Alice")
    p = prepare(g, loop(calls, 0))
    assert p.names == ("fix/0/find", "fix/0/clean")
    result = protect(p)
    assert (calls.count("find"), calls.count("decide")) == (1, 0)
    assert result.exhausted(a) == ()
    assert [r.code for r in result.outcome(a).reasons] == ["failed"]


def test_mixed_targets_take_their_own_paths() -> None:
    calls = Calls()
    g, (a, b) = graph("plain", "Alice")
    result = protect(prepare(g, loop(calls, 2)))
    assert result.protected == {a: "plain", b: "[X]"}
    assert (a, "fix/1/redact", "skipped", 1) in result.ledger(iterations=True)
    assert (b, "fix/1/redact", "succeeded") in result.ledger()


def test_no_eligible_path() -> None:
    calls = Calls()
    g, (a,) = graph("Alice")
    result = protect(prepare(g, loop(calls, 1, rule=lambda f: "maybe")))
    assert result.outcome(a).reason == "no_eligible_path"


def test_worst_case_visits_counted() -> None:
    calls = Calls()
    g, _ = graph("Alice", "Bob")
    p = prepare(g, loop(calls, 2))
    # per target: 3 evaluations x 1 + 2 bodies x 2 = 7; two targets
    assert (p.planned_requests.value, p.planned_requests.bound) == (14, "upper")
    assert sum(n.endswith("/find") for n in p.names) == 3
    assert sum(n.endswith("/decide") for n in p.names) == 2
    assert sum(n.endswith("/redact") for n in p.names) == 2


def test_unsupported_hard_budget_rejected_before_effect() -> None:
    calls = Calls()
    g, _ = graph("Alice")
    assert rejected(lambda: prepare(g, loop(calls, 2), request_budget=6)) == "over_request_budget"
    assert rejected(lambda: prepare(g, loop(calls, 50), limits=Limits(max_operations=32))) == "over_limit"
    assert calls.log == []


def test_invalid_repair() -> None:
    calls = Calls()
    body = Workflow("b", ())
    assert rejected(lambda: Repair("r", body, find(calls), decide(calls), -1, findings=FINDINGS)) == "invalid_repair"
    assert rejected(lambda: Repair("r", body, find(calls), decide(calls), True, findings=FINDINGS)) == "invalid_repair"
    assert rejected(lambda: Repair("r", body, find(calls), find(calls), 1, findings=FINDINGS)) == "invalid_repair"


def test_stale_verdict_from_prior_visit() -> None:
    """The final candidate's coverage never uses an earlier iteration's evidence: a verifier that returns the
    passing verdict it made at iteration 0 on the repaired candidate does not qualify it."""
    calls = Calls()
    kept: list[Assessment] = []

    def sticky(text: str, assess: Assessor) -> Assessment:
        if not kept:
            kept.append(assess(True))
        return kept[0]

    v = Operation.verifier("clean", sticky, checks=("clean",), subject=(sdk.TEXT,))
    g, (a,) = graph("Alice")
    w = loop(calls, 1, rule=lambda f: "repair", evaluate=Workflow("ev", (find(calls), v)))
    result = protect(prepare(g, w))
    assert result.iterations(a) == {"fix": 1}
    assert not result.outcome(a).protected
    assert [r.code for r in result.outcome(a).reasons] == ["stale_assessment"]


def test_evidence_at_iteration_zero_does_not_cover_a_skipped_bound() -> None:
    """A target that passes at iteration 0 is qualified by iteration 0's verdict; the bound's verifier never ran
    for it and is not required of it."""
    calls = Calls()
    g, (a,) = graph("plain")
    result = protect(prepare(g, loop(calls, 3)))
    assert result.outcome(a).protected
    assert calls.count("clean") == 1


def _requests(result: Any) -> dict[tuple[str, int], int | None]:
    """Observed requests per (operation, iteration) entry."""
    names = result.prepared.names
    return {(names[e.node], result.prepared._iterations[e.node]): e.observed_requests for e in result.state.entries}


def test_changing_only_decide_changes_routing() -> None:
    """Swap the eligibility rule and hold the evaluator fixed: routing changes, and the shared evaluation's
    per-operation requests and findings are identical."""
    runs = []
    for rule in (None, lambda f: "pass"):
        calls = Calls()
        g, (a,) = graph("Alice")
        result = protect(prepare(g, loop(calls, 2, rule=rule)))
        runs.append((result, a, calls))
    (r1, a1, c1), (r2, a2, c2) = runs
    assert r1.iterations(a1) == {"fix": 1} and r2.iterations(a2) == {"fix": 0}
    shared = [("fix/0/find", 0), ("fix/0/clean", 0)]
    q1, q2 = _requests(r1), _requests(r2)
    assert [q1[k] for k in shared] == [q2[k] for k in shared] == [1, None]
    assert r1.value(a1, FINDINGS, producer="fix/0/find") == r2.value(a2, FINDINGS, producer="fix/0/find")
    assert r1.value(a1, FINDINGS, producer="fix/0/find") == ("Alice",)
    assert ("fix/1/find", 1) in q1 and ("fix/1/find", 1) not in q2


def test_replacing_one_evaluate_operation_keeps_the_others() -> None:
    """Inside a nested evaluate, replace the scorer and hold the rest: its value reaches the operation that reads
    it, and the other operations' attempts, requests and findings are identical."""
    merged: list[list[str]] = []

    def scorer(name: str, out: str) -> Operation:
        def fn(text: str) -> str:
            report_requests(3)
            return out

        return Operation(name, fn, outputs=(sdk.OperationIO("score", sdk.TEXT.kind),), requests=Requests.exact(3))

    def merge(log: list[str]) -> Operation:
        def fn(hits: tuple[str, ...], score: str) -> tuple[str, ...]:
            log.append(score)
            report_requests(1)
            return hits

        return Operation(
            "merge",
            fn,
            inputs=(sdk.OperationIO("hits", FINDINGS.kind), sdk.OperationIO("score", sdk.TEXT.kind)),
            outputs=(FINDINGS,),
            requests=Requests.exact(1),
        )

    def hits(calls: Calls) -> Operation:
        op = find(calls)
        return Operation("hits", op.fn, outputs=(sdk.OperationIO("hits", FINDINGS.kind),), requests=op.requests)

    runs = []
    for score in (scorer("score", "a"), scorer("score2", "b")):
        calls = Calls()
        log: list[str] = []
        merged.append(log)
        g, (a,) = graph("Alice")
        ev = Workflow("ev", (hits(calls), score, merge(log), clean(calls)))
        result = protect(prepare(g, loop(calls, 2, evaluate=ev)))
        others = {k: v for k, v in _requests(result).items() if "score" not in k[0]}
        attempts = [(x.operation, x.status, x.iteration) for x in result.attempts if "score" not in x.operation]
        runs.append((others, attempts, calls.log, tuple(result.protected.values())))
    assert merged == [["a", "a"], ["b", "b"]]  # the replaced operation's output is read
    assert runs[0] == runs[1]


def test_phase_scoped_body_runs_once_per_iteration_over_reaching_targets() -> None:
    calls = Calls()
    seen: list[tuple[str, ...]] = []

    def body(text: tuple[str, ...], findings: tuple[tuple[str, ...], ...]) -> list[str]:
        seen.append(text)
        return [t.replace(f[0], "[X]") for t, f in zip(text, findings)]

    phase = Operation.phase_scoped("redact", body, inputs=(sdk.TEXT, FINDINGS))
    r = Repair(
        "fix",
        Workflow("body", (phase,)),
        Workflow("ev", (find(calls), clean(calls))),
        decide(calls),
        3,
        findings=FINDINGS,
    )
    g, (a, b, c) = graph("Alice Bob", "Carol", "plain")
    result = protect(prepare(g, Workflow("w", (r,), requires=("clean",))))
    assert seen == [("Alice Bob", "Carol"), ("[X] Bob",)]
    assert result.protected == {a: "[X] [X]", b: "[X]", c: "plain"}


def test_cancel_before_next_iteration() -> None:
    calls = Calls()
    token = CancelToken()

    def rule(findings: tuple[str, ...]) -> str:
        token.cancel()
        return "repair"

    g, (a,) = graph("Alice")
    result = run_in_frame(protect, prepare(g, loop(calls, 2, rule=rule)), token=token)
    assert calls.count("redact") == 0
    assert result.outcome(a).terminal == "cancelled"


def test_evaluate_outputs_other_than_findings_stay_inside_the_loop() -> None:
    """Only ``text`` and ``findings`` leave a Repair: a reader of another evaluate output after the loop would get
    the first candidate's value on a repaired target, so it is unbound."""
    calls = Calls()
    score = Operation("score", lambda text: f"score-of:{text}", outputs=(sdk.OperationIO("score", sdk.TEXT.kind),))
    reader = Operation(
        "reader",
        lambda score: score,
        inputs=(sdk.OperationIO("score", sdk.TEXT.kind),),
        outputs=(sdk.OperationIO("seen", sdk.TEXT.kind),),
    )
    ev = Workflow("ev", (find(calls), score, clean(calls)))
    r = Repair("fix", Workflow("body", (redact_one(calls),)), ev, decide(calls), 2, findings=FINDINGS)
    g, _ = graph("Alice")
    assert rejected(lambda: prepare(g, Workflow("w", (r, reader), requires=("clean",)))) == "unbound_input"


def test_body_must_output_text() -> None:
    calls = Calls()
    note = Operation("note", lambda text: "n", outputs=(sdk.OperationIO("note", sdk.TEXT.kind),))
    assert (
        rejected(lambda: Repair("r", Workflow("b", (note,)), find(calls), decide(calls), 1, findings=FINDINGS))
        == "invalid_repair"
    )


def test_capabilities_need_only_caller_operations() -> None:
    calls = Calls()
    g, (a,) = graph("Alice")
    w = loop(calls, 1)
    named = prepare(g, w).names
    assert not any(n.endswith("/bound") for n in named)
    result = protect(prepare(g, w, capabilities=named))
    assert result.protected == {a: "[X]"}


def test_a_marked_caller_operation_is_not_admitted() -> None:
    """A private marker on a callback cannot grant a capability."""

    def fn(text: str) -> str:
        return text

    setattr(fn, "_repair_bound", True)
    g, _ = graph("x")
    w = Workflow("w", (Operation("op", fn),))
    assert rejected(lambda: prepare(g, w, capabilities=("nothing",))) == "capability_not_admitted"


def test_a_mock_operation_is_not_admitted() -> None:
    from unittest.mock import MagicMock

    g, _ = graph("x")
    w = Workflow("w", (Operation("op", MagicMock(return_value="x")),))
    assert rejected(lambda: prepare(g, w, capabilities=("nothing",))) == "capability_not_admitted"


def test_evidence_check_is_linear_in_a_chain_of_two_input_operations(monkeypatch: Any) -> None:
    """Each resolved source is derived once per target: a chain of non-text operations that each read and replace
    two inputs does not re-walk its predecessors per input."""
    from anonymizer.engine.graph_core import evidence as ex
    from anonymizer.engine.graph_core.authoring import Limits

    first = Operation(
        "first",
        lambda text: {"a": text, "b": text},
        outputs=(sdk.OperationIO("a", sdk.TEXT.kind), sdk.OperationIO("b", sdk.TEXT.kind)),
    )
    chain = [
        Operation(
            f"op{i}",
            lambda a, b: {"a": a, "b": b},
            inputs=(sdk.OperationIO("a", sdk.TEXT.kind), sdk.OperationIO("b", sdk.TEXT.kind)),
            outputs=(sdk.OperationIO("a", sdk.TEXT.kind), sdk.OperationIO("b", sdk.TEXT.kind)),
        )
        for i in range(16)
    ]
    v = Operation.verifier(
        "v",
        lambda a, assess: assess(True),
        inputs=(sdk.OperationIO("a", sdk.TEXT.kind),),
        checks=("v",),
        subject=(sdk.OperationIO("a", sdk.TEXT.kind),),
    )
    g, (t,) = graph("x")
    p = prepare(g, Workflow("w", (first, *chain, v), requires=("v",)), limits=Limits(max_operations=64))
    calls = 0
    real = ex.resolve

    def counting(row: Any, source: Any) -> Any:
        nonlocal calls
        calls += 1
        return real(row, source)

    monkeypatch.setattr(ex, "resolve", counting)
    result = protect(p)
    assert result.outcome(t).protected
    assert 0 < calls < 200  # unmemoized: about 2**17


def test_a_repair_past_the_operation_limit_is_over_limit_before_expansion() -> None:
    calls = Calls()
    g, _ = graph("Alice")
    assert rejected(lambda: prepare(g, loop(calls, 1000))) == "over_limit"
    assert rejected(lambda: prepare(g, loop(calls, 10**9))) == "over_limit"


def test_the_declared_size_matches_the_expansion() -> None:
    from anonymizer.engine.graph_core.execution import _size

    calls = Calls()
    g, _ = graph("Alice")
    for n in (0, 1, 3):
        w = loop(calls, n, evaluate=Workflow("ev", (find(calls), clean(calls))))
        assert _size(w.steps) == len(prepare(g, w).names)


def test_a_repair_the_target_never_entered_is_not_reported() -> None:
    from anonymizer.engine.graph_core.authoring import Branch

    calls = Calls()
    rep = Repair("fix", Workflow("body", (redact_one(calls),)), find(calls), decide(calls), 2, findings=FINDINGS)
    pick = Operation("pick", lambda text: "skip" if text == "plain" else "fix", outputs=(sdk.ARM,))
    br = Branch("b", pick, {"skip": Workflow("s", ()), "fix": Workflow("f", (rep,))})
    g, (a, b) = graph("plain", "Alice")
    result = protect(prepare(g, Workflow("w", (br,))))
    assert result.iterations(a) == {}
    assert result.iterations(b) == {"b/fix/fix": 1}
    assert result.summary().iterations == (("b/fix/fix=1", 1),)


def test_prepare_is_linear_in_a_chain_of_repairs(monkeypatch: Any) -> None:
    """Sequential repairs, and a repair after branches whose arms leave ``text`` alone, walk each ``KChoice`` once."""
    import time

    from anonymizer.engine.graph_core import evidence as ex

    calls = Calls()

    def repair(i: int) -> Repair:
        return Repair(
            f"fix{i}",
            Workflow("body", (redact_one(calls),)),
            Workflow("ev", (find(calls), clean(calls))),
            decide(calls),
            1,
            findings=FINDINGS,
        )

    pick = Operation("pick", lambda text: "a", outputs=(sdk.ARM,))
    branches = tuple(Branch(f"b{i}", pick, {"a": Workflow("a", ()), "b": Workflow("b", ())}) for i in range(20))
    walked = 0
    real = ex._versions

    def counting(*args: Any) -> Any:
        nonlocal walked
        walked += 1
        assert walked < 200, "unmemoized: about 2**21 calls"
        return real(*args)

    monkeypatch.setattr(ex, "_versions", counting)
    g, _ = graph("Alice")
    start = time.perf_counter()
    for steps in ((repair(0), repair(1), repair(2), repair(3)), (*branches, repair(0))):
        walked = 0
        prepare(g, Workflow("w", steps, requires=("clean",)))
        assert walked > 0
    assert time.perf_counter() - start < 1  # unmemoized: about 3 s for the second


@pytest.mark.parametrize("grouped", [False, True])
def test_remaining_without_findings_tracks_only_entered_rounds(grouped: bool) -> None:
    seen: list[int] = []

    def revise(remaining: int) -> str:
        seen.append(remaining)
        return "retry" if remaining else "done"

    def batch(remaining: tuple[int, ...]) -> list[str]:
        return [revise(left) for left in remaining]

    body = (
        Operation.phase_scoped("edit", batch, (sdk.REMAINING,))
        if grouped
        else Operation("edit", revise, (sdk.REMAINING,))
    )
    review = Operation.verifier(
        "check", lambda text, assess: assess(text == "done"), checks=("ok",), subject=(sdk.TEXT,)
    )
    decide = Operation("select", lambda text: "pass" if text == "done" else "repair", outputs=(sdk.ARM,))
    repair = Repair("fix", Workflow("body", (body,)), review, decide, 2)
    g, targets = graph("done", "revise", "retry")
    workflow = Workflow("w", (repair,), requires=("ok",))
    assert rejected(lambda: prepare(g, workflow, limits=Limits(max_operations=6))) == "over_limit"
    prepared = prepare(g, workflow, limits=Limits(max_operations=7))
    assert len(prepared.names) == 7
    assert not any(name.endswith("/bound") for name in prepared.names)
    result = protect(prepared)
    assert tuple(result.protected.values()) == ("done", "done", "done")
    assert seen == [1, 1, 0, 0] if grouped else sorted(seen) == [0, 0, 1, 1]
    assert [result.iterations(d)["fix"] for d in targets] == [0, 2, 2]
    assert all(result.value(d, sdk.REMAINING) is None for d in targets)
