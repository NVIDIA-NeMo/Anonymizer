# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A verdict counts only if it was made by the ``assess`` its verifier call received."""

from __future__ import annotations

import copy
import pickle
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pytest

import anonymizer.graph as graph
from anonymizer.engine.graph_core import ports

NAME = "Alice"


class Rig:
    """One prepared workflow, run repeatedly: ``rewrite`` emits ``candidate`` and ``check`` returns
    ``verdict(assess)``, or a fresh assessment when ``verdict`` is None."""

    def __init__(self, requires: tuple[str, ...] = ("no_name",)) -> None:
        self.candidate = ""
        self.verdict: Any = None
        self.issued: list[graph.Assessment] = []
        self.assessors: list[graph.Assessor] = []
        scope = graph.GraphScope()
        self.target = scope.datum(f"{NAME} wrote this.")
        rewrite = graph.Operation("rewrite", lambda text: self.candidate)
        check = graph.Operation.verifier("check", self.check, checks=("no_name",), subject=(graph.TEXT,))
        workflow = graph.Workflow("w", (rewrite, check), requires=requires)
        self.prepared = graph.prepare(graph.ProtectionGraph(scope, (self.target,)), workflow)

    def check(self, text: str, assess: graph.Assessor) -> graph.Assessment:
        self.assessors.append(assess)
        assessment = self.verdict(assess) if self.verdict else assess(NAME not in text, "name_present")
        self.issued.append(assessment)
        return assessment

    def run(self, candidate: str) -> graph.ProtectionResult:
        self.candidate = candidate
        return graph.protect(self.prepared)


STALE = (graph.Reason("stale_assessment", "no_name", "check"),)


def test_reused_verdict_does_not_release_a_changed_candidate() -> None:
    rig = Rig()
    first = rig.run("[NAME] wrote this.")
    assert first.outcome(rig.target).qualification == "met"
    passed = rig.issued[-1]

    rig.verdict = lambda assess: passed
    reused = rig.run(f"{NAME} wrote this, again.")
    outcome = reused.outcome(rig.target)
    assert (outcome.terminal, outcome.qualification, outcome.protected) == ("success", "not_met", False)
    assert outcome.reasons == STALE
    assert reused.protected == {}
    assert reused.consistent


def test_assessor_from_an_earlier_run_is_stale() -> None:
    rig = Rig()
    rig.run("[NAME] wrote this.")
    kept = pickle.dumps(rig.assessors[-1])
    rig.verdict = lambda assess: pickle.loads(kept)(True)
    outcome = rig.run(f"{NAME} wrote this.").outcome(rig.target)
    assert (outcome.qualification, outcome.reasons) == ("not_met", STALE)


def test_fresh_verdict_on_a_forwarded_target_counts() -> None:
    """A step that forwards ``target`` on its own output does not affect a verdict made by ``assess``."""
    scope = graph.GraphScope()
    target = scope.datum("quiet text")
    shout = graph.Operation(
        "shout", lambda text, target: {"text": text.upper(), "target": target},
        (graph.TEXT, graph.TARGET), (graph.TEXT, graph.TARGET),
    )  # fmt: skip
    check = graph.Operation.verifier(
        "check", lambda text, assess: assess(text.isupper(), "lowercase"), checks=("upper",), subject=(graph.TEXT,)
    )
    workflow = graph.Workflow("w", (shout, check), requires=("upper",))
    result = graph.protect(graph.prepare(graph.ProtectionGraph(scope, (target,)), workflow))
    outcome = result.outcome(target)
    assert (outcome.qualification, outcome.reasons) == ("met", ())
    assert result.protected == {target: "QUIET TEXT"}


@pytest.mark.parametrize("direct", [False, True], ids=["assess", "direct-assessment"])
def test_forwarded_foreign_target_cannot_misattribute_an_assess_verdict(direct: bool) -> None:
    """A verdict from ``assess`` names the target its call was issued for, whatever ``target`` a step forwarded; a
    directly built one naming the forwarded foreign target still breaks attribution."""
    scope = graph.GraphScope()
    targets = (scope.datum("one"), scope.datum("two"))
    swap = {targets[0]: targets[1], targets[1]: targets[0]}
    blame = graph.Operation(
        "blame", lambda text, target: {"text": text, "target": swap[target]},
        (graph.TEXT, graph.TARGET), (graph.TEXT, graph.TARGET),
    )  # fmt: skip

    def check(text: str, target: graph.Datum, assess: graph.Assessor) -> graph.Assessment:
        return graph.Assessment(True, target) if direct else assess(True)

    verifier = graph.Operation.verifier(
        "check", check, (graph.TEXT, graph.TARGET), checks=("c",), subject=(graph.TEXT,)
    )
    workflow = graph.Workflow("w", (blame, verifier), requires=("c",))
    result = graph.protect(graph.prepare(graph.ProtectionGraph(scope, targets), workflow))
    if direct:
        assert not result.consistent
        assert result.protected == {}
        assert all(result.outcome(t).reason == "inconsistent_invocation" for t in targets)
    else:
        assert result.consistent
        assert result.protected == {targets[0]: "one", targets[1]: "two"}
        for target in targets:
            value = result.value(target, ports.ASSESSMENT)
            assert value is not None and value.target == target


def test_reconstruct_accepts_an_unpickled_copy_of_a_part() -> None:
    """An unpickled datum equals the graph's, so naming both is one part, not a position conflict."""
    scope = graph.GraphScope()
    first, second = scope.datum("one"), scope.datum("two")
    verifier = graph.Operation.verifier(
        "check", lambda text, assess: assess(True), checks=("c",), subject=(graph.TEXT,)
    )
    workflow = graph.Workflow("w", (graph.Operation("keep", lambda text: text), verifier), requires=("c",))
    result = graph.protect(graph.prepare(graph.ProtectionGraph(scope, (first, second)), workflow))
    assert result.reconstruct([first, pickle.loads(pickle.dumps(first))], {first: 0}) == "one"
    with pytest.raises(graph.GraphRejection) as rejected:
        result.reconstruct([first, second], {first: 0, second: 0})
    assert rejected.value.code == "conflicting_position"


def test_prepare_once_run_three_times() -> None:
    """A passes fresh; A's verdict returned for B is not counted; B assessed afresh fails on its own evidence."""
    rig = Rig()
    a = rig.run("[NAME] wrote this.")
    assert a.protected == {rig.target: "[NAME] wrote this."}

    passed = rig.issued[-1]
    rig.verdict = lambda assess: passed
    b_reused = rig.run(f"{NAME} wrote this.")
    assert b_reused.protected == {}
    assert b_reused.outcome(rig.target).reason == "stale_assessment"

    rig.verdict = None
    b_fresh = rig.run(f"{NAME} wrote this.")
    assert b_fresh.protected == {}
    assert b_fresh.outcome(rig.target).reasons == (graph.Reason("failed", "no_name", "check", "name_present"),)


def test_fresh_verdict_per_candidate_still_passes() -> None:
    rig = Rig()
    for candidate in ("[NAME] wrote this.", "[NAME] wrote this, again.", "Someone wrote this."):
        result = rig.run(candidate)
        assert result.protected == {rig.target: candidate}
        assert result.outcome(rig.target).reasons == ()


def test_directly_built_assessment_is_not_counted() -> None:
    """An ``Assessment`` built directly, even naming the right target, was not made by the call's ``assess``."""
    rig = Rig()
    rig.verdict = lambda assess: graph.Assessment(True, rig.target)
    outcome = rig.run("[NAME] wrote this.").outcome(rig.target)
    assert (outcome.qualification, outcome.reasons) == ("not_met", STALE)


def test_verdict_from_an_earlier_candidate_in_the_same_run_is_not_counted() -> None:
    """A verifier that caches its verdict and runs before and after a rewrite cannot carry its first verdict over."""
    scope = graph.GraphScope()
    target = scope.datum(f"{NAME} wrote this.")
    cache: dict[str, graph.Assessment] = {}

    def check(text: str, assess: graph.Assessor) -> graph.Assessment:
        return cache.setdefault("verdict", assess(True))

    def verifier(name: str) -> graph.Operation:
        return graph.Operation.verifier(name, check, checks=("no_name",), subject=(graph.TEXT,))

    leak = graph.Operation("leak", lambda text: text + " " + NAME)
    workflow = graph.Workflow("w", (verifier("early"), leak, verifier("late")), requires=("no_name",))
    outcome = graph.protect(graph.prepare(graph.ProtectionGraph(scope, (target,)), workflow)).outcome(target)
    assert (outcome.qualification, outcome.protected) == ("not_met", False)
    assert outcome.reasons == (graph.Reason("stale_assessment", "no_name", "late"),)


def test_one_assessment_returned_for_two_checks_is_stale() -> None:
    """A verdict made for one check's verifier does not answer another check on the same candidate."""
    scope = graph.GraphScope()
    target = scope.datum("[NAME] wrote this.")
    made: list[graph.Assessment] = []
    first = graph.Operation.verifier(
        "check-a", lambda text, assess: made.append(assess(True)) or made[-1], checks=("a",), subject=(graph.TEXT,)
    )
    second = graph.Operation.verifier("check-b", lambda text, assess: made[-1], checks=("b",), subject=(graph.TEXT,))
    workflow = graph.Workflow("w", (first, second), requires=("a", "b"))
    outcome = graph.protect(graph.prepare(graph.ProtectionGraph(scope, (target,)), workflow)).outcome(target)
    assert (outcome.qualification, outcome.protected) == ("not_met", False)
    assert outcome.reasons == (graph.Reason("stale_assessment", "b", "check-b"),)


def test_stale_advisory_could_not_assess() -> None:
    rig = Rig(requires=())
    rig.run("[NAME] wrote this.")
    passed = rig.issued[-1]
    rig.verdict = lambda assess: passed
    outcome = rig.run(f"{NAME} wrote this.").outcome(rig.target)
    assert outcome.advisories == (graph.Advisory("no_name", "check", "could_not_assess", "stale_assessment"),)


@pytest.mark.parametrize("swapped", [False, True], ids=["in-order", "swapped"])
def test_phase_scoped_verifier_assesses_by_position(swapped: bool) -> None:
    """``assess[i]`` is target ``i``'s; returning another position's verdict breaks attribution."""
    scope = graph.GraphScope()
    targets = tuple(scope.datum(t) for t in ("one", "two"))

    def check(text: tuple[str, ...], assess: tuple[graph.Assessor, ...]) -> list[graph.Assessment]:
        return [a(True) for a in (assess[::-1] if swapped else assess)]

    op = graph.Operation(
        "check", check, (graph.TEXT, ports.ASSESS), (ports.ASSESSMENT,),
        scope="phase_scoped", checks=("c",), subject=(graph.TEXT,),
    )  # fmt: skip
    workflow = graph.Workflow("w", (op,), requires=("c",))
    result = graph.protect(graph.prepare(graph.ProtectionGraph(scope, targets), workflow))
    assert result.consistent is not swapped
    assert result.protected == ({} if swapped else {targets[0]: "one", targets[1]: "two"})


def test_assessor_carries_no_text() -> None:
    """The ``assess`` a verifier receives pickles without its target's text, so a worker never receives it."""
    scope = graph.GraphScope()
    target = scope.datum("Alice Example, 12 Main Street. " * 4_000)
    payloads: list[bytes] = []
    verifier = graph.Operation.verifier(
        "check", lambda text, assess: payloads.append(pickle.dumps(assess)) or assess(True), checks=("c",),
        subject=(graph.TEXT,),
    )  # fmt: skip
    result = graph.protect(graph.prepare(graph.ProtectionGraph(scope, (target,)), graph.Workflow("w", (verifier,))))
    assert result.outcome(target).advisories == (graph.Advisory("c", "check", "passed"),)
    (payload,) = payloads
    assert b"Alice Example" not in payload and len(payload) < 1_000


# A verdict made by ``assess`` counts wherever it was made: returned directly, copied, pickled, or built in a worker
# process from a pickled ``assess``.


def _assess(text: str, assess: graph.Assessor) -> graph.Assessment:
    """Module level so a process-pool worker can run it."""
    return assess(NAME not in text, "name_present")


def _protect_with(check: Callable[..., Any], *, phase: bool = False) -> tuple[graph.Datum, graph.ProtectionResult]:
    scope = graph.GraphScope()
    target = scope.datum("[NAME] wrote this.")
    if phase:
        op = graph.Operation(
            "check", check, (graph.TEXT, ports.ASSESS), (ports.ASSESSMENT,),
            scope="phase_scoped", checks=("no_name",), subject=(graph.TEXT,),
        )  # fmt: skip
    else:
        op = graph.Operation.verifier("check", check, checks=("no_name",), subject=(graph.TEXT,))
    workflow = graph.Workflow("w", (op,), requires=("no_name",))
    return target, graph.protect(graph.prepare(graph.ProtectionGraph(scope, (target,)), workflow))


@pytest.mark.parametrize(
    "through",
    [
        pytest.param(lambda a: a, id="returned-directly"),
        pytest.param(lambda a: pickle.loads(pickle.dumps(a)), id="pickle-round-trip"),
        pytest.param(copy.deepcopy, id="deepcopy"),
    ],
)
def test_fresh_verdict_survives_copy_and_pickle(through: Callable[[graph.Assessment], graph.Assessment]) -> None:
    target, result = _protect_with(lambda text, assess: through(_assess(text, assess)))
    outcome = result.outcome(target)
    assert (outcome.qualification, outcome.reasons, outcome.protected) == ("met", (), True)
    assessment = result.value(target, ports.ASSESSMENT)
    assert assessment is not None and assessment.target == target
    assert result.consistent


def test_verdict_built_in_a_process_pool_worker_counts() -> None:
    with ProcessPoolExecutor(max_workers=1) as pool:
        target, result = _protect_with(lambda text, assess: pool.submit(_assess, text, assess).result())
    outcome = result.outcome(target)
    assert (outcome.qualification, outcome.reasons, outcome.protected) == ("met", (), True)
    assert result.consistent


@pytest.mark.parametrize("in_worker", [False, True], ids=["parent-calls-assess", "worker-calls-assess"])
def test_phase_scoped_verdicts_built_in_a_process_pool_count(in_worker: bool) -> None:
    def check(text: tuple[str, ...], assess: tuple[graph.Assessor, ...]) -> list[graph.Assessment]:
        if in_worker:
            return list(pool.map(_assess, text, assess))
        found = pool.map(str.__contains__, text, [NAME] * len(text))  # raw results; the parent makes the verdicts
        return [a(not leaked, "name_present") for a, leaked in zip(assess, found)]

    with ProcessPoolExecutor(max_workers=1) as pool:
        target, result = _protect_with(check, phase=True)
    outcome = result.outcome(target)
    assert (outcome.qualification, outcome.reasons, outcome.protected) == ("met", (), True)
    assert result.consistent


def _upper(text: str, assess: graph.Assessor) -> graph.Assessment:
    return assess(text.isupper(), "lowercase")


def test_reused_failed_and_worker_verdicts_by_row() -> None:
    """Three rows of one required uppercase check: the verdict another verifier made is stale, the verifier's own
    ``False`` fails, and its own verdict made in a worker process meets the check."""
    scope = graph.GraphScope()
    targets = tuple(scope.datum(t) for t in ("hello", "hello", "HELLO"))
    nonempty_verdicts: list[graph.Assessment] = []
    upper_calls: list[int] = []

    def nonempty(text: str, assess: graph.Assessor) -> graph.Assessment:
        nonempty_verdicts.append(assess(bool(text), "empty"))
        return nonempty_verdicts[-1]

    def upper(text: str, assess: graph.Assessor) -> graph.Assessment:
        row = len(upper_calls)
        upper_calls.append(row)
        if row == 0:
            return nonempty_verdicts[0]
        return _upper(text, assess) if row == 1 else pool.submit(_upper, text, assess).result()

    steps = (
        graph.Operation.verifier("nonempty", nonempty, checks=("nonempty",), subject=(graph.TEXT,)),
        graph.Operation.verifier("upper", upper, checks=("upper",), subject=(graph.TEXT,)),
    )
    workflow = graph.Workflow("w", steps, requires=("nonempty", "upper"))
    with ProcessPoolExecutor(max_workers=1) as pool:
        result = graph.protect(graph.prepare(graph.ProtectionGraph(scope, targets), workflow))
    assert [(o.qualification, o.reasons) for o in result.outcomes] == [
        ("not_met", (graph.Reason("stale_assessment", "upper", "upper"),)),
        ("not_met", (graph.Reason("failed", "upper", "upper", "lowercase"),)),
        ("met", ()),
    ]
    assert result.protected == {targets[2]: "HELLO"}
    assert result.consistent


@pytest.mark.parametrize(
    ("satisfied", "qualification", "reasons"),
    [
        (True, "met", ()),
        (False, "not_met", (graph.Reason("failed", "no_name", "check", "name_present"),)),
        (None, "not_met", (graph.Reason("could_not_assess", "no_name", "check", "name_present"),)),
        (np.bool_(True), "not_met", (graph.Reason("raised"),)),
        (1, "not_met", (graph.Reason("raised"),)),
        ("yes", "not_met", (graph.Reason("raised"),)),
    ],
    ids=["True", "False", "None", "np.bool_", "int-1", "str"],
)
def test_assess_accepts_only_bool_or_none(
    satisfied: Any, qualification: str, reasons: tuple[graph.Reason, ...]
) -> None:
    """Reconciliation passes only ``satisfied is True``, so ``assess`` raises on a truthy non-bool instead of letting
    it count as a silent ``failed``."""
    rig = Rig()
    rig.verdict = lambda assess: assess(satisfied, "name_present")
    outcome = rig.run("[NAME] wrote this.").outcome(rig.target)
    assert (outcome.qualification, outcome.reasons) == (qualification, reasons)
    raised = reasons == (graph.Reason("raised"),)
    assert outcome.terminal == ("failed" if raised else "success")
    if raised:
        assert isinstance(outcome.error, TypeError)
        kind = {np.bool_: "numpy.bool", int: "int", str: "str"}[type(satisfied)]
        assert str(outcome.error) == (f"assess: satisfied must be True, False or None; got {kind} {satisfied!r}")
