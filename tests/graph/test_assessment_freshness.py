# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A verdict counts only for the candidate it was issued for: it must carry the ``target`` its call was handed."""

from __future__ import annotations

import copy
import pickle
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import pytest

import anonymizer.graph as graph

NAME = "Alice"


class Rig:
    """One prepared workflow, run repeatedly: ``rewrite`` emits ``candidate`` and ``check`` returns ``verdict``'s
    result, or a fresh assessment when ``verdict`` is None."""

    def __init__(self, requires: tuple[str, ...] = ("no_name",)) -> None:
        self.candidate = ""
        self.verdict: Any = None
        self.issued: list[graph.Assessment] = []
        scope = graph.GraphScope()
        self.target = scope.datum(f"{NAME} wrote this.")
        rewrite = graph.Operation("rewrite", lambda text: self.candidate)
        check = graph.Operation.verifier(
            "check", self.check, {"text": "text", "target": "datum"}, checks=("no_name",), subject=("text",)
        )
        workflow = graph.Workflow("w", (rewrite, check), requires=requires)
        self.prepared = graph.prepare(graph.ProtectionGraph(scope, (self.target,)), workflow)

    def check(self, text: str, target: graph.Datum) -> graph.Assessment:
        assessment = self.verdict() if self.verdict else graph.Assessment(NAME not in text, target, "name_present")
        self.issued.append(assessment)
        return assessment

    def run(self, candidate: str) -> graph.ProtectionResult:
        self.candidate = candidate
        return graph.protect(self.prepared)


def test_reused_verdict_does_not_release_a_changed_candidate() -> None:
    rig = Rig()
    first = rig.run("[NAME] wrote this.")
    assert first.outcome(rig.target).qualification == "met"
    passed = rig.issued[-1]

    rig.verdict = lambda: passed
    reused = rig.run(f"{NAME} wrote this, again.")
    outcome = reused.outcome(rig.target)
    assert (outcome.terminal, outcome.qualification, outcome.protected) == ("success", "not_met", False)
    assert outcome.reasons == (graph.Reason("stale_assessment", "no_name", "check"),)
    assert reused.protected == {}
    assert reused.consistent


def test_fresh_verdict_on_a_forwarded_target_counts() -> None:
    """A step that forwards ``target`` on its own output does not make a fresh verdict built from it stale."""
    scope = graph.GraphScope()
    target = scope.datum("quiet text")
    shout = graph.Operation(
        "shout", lambda text, target: {"text": text.upper(), "target": target},
        {"text": "text", "target": "datum"}, {"text": "text", "target": "datum"},
    )  # fmt: skip
    check = graph.Operation.verifier(
        "check", lambda text, target: graph.Assessment(text.isupper(), target, "lowercase"),
        {"text": "text", "target": "datum"}, checks=("upper",), subject=("text",),
    )  # fmt: skip
    workflow = graph.Workflow("w", (shout, check), requires=("upper",))
    result = graph.protect(graph.prepare(graph.ProtectionGraph(scope, (target,)), workflow))
    outcome = result.outcome(target)
    assert (outcome.qualification, outcome.reasons) == ("met", ())
    assert result.protected == {target: "QUIET TEXT"}


def test_forwarded_foreign_target_still_breaks_attribution() -> None:
    scope = graph.GraphScope()
    targets = (scope.datum("one"), scope.datum("two"))
    swap = {targets[0]: targets[1], targets[1]: targets[0]}
    blame = graph.Operation(
        "blame", lambda text, target: {"text": text, "target": swap[target]},
        {"text": "text", "target": "datum"}, {"text": "text", "target": "datum"},
    )  # fmt: skip
    check = graph.Operation.verifier(
        "check", lambda text, target: graph.Assessment(True, target),
        {"text": "text", "target": "datum"}, checks=("c",), subject=("text",),
    )  # fmt: skip
    workflow = graph.Workflow("w", (blame, check), requires=("c",))
    result = graph.protect(graph.prepare(graph.ProtectionGraph(scope, targets), workflow))
    assert not result.consistent
    assert result.protected == {}
    assert all(result.outcome(t).reason == "inconsistent_invocation" for t in targets)


def test_reconstruct_accepts_the_target_a_verifier_received() -> None:
    """The target a step received equals the graph's datum, so naming both is one part, not a position conflict."""
    scope = graph.GraphScope()
    first, second = scope.datum("one"), scope.datum("two")
    seen: dict[graph.Datum, graph.Datum] = {}

    def check(text: str, target: graph.Datum) -> graph.Assessment:
        seen[target] = target
        return graph.Assessment(True, target)

    verifier = graph.Operation.verifier(
        "check", check, {"text": "text", "target": "datum"}, checks=("c",), subject=("text",)
    )
    workflow = graph.Workflow("w", (graph.Operation("keep", lambda text: text), verifier), requires=("c",))
    result = graph.protect(graph.prepare(graph.ProtectionGraph(scope, (first, second)), workflow))
    assert result.reconstruct([first, seen[first]], {first: 0}) == "one"
    with pytest.raises(graph.GraphRejection) as rejected:
        result.reconstruct([first, second], {first: 0, second: 0})
    assert rejected.value.code == "conflicting_position"


def test_prepare_once_run_three_times() -> None:
    """A passes fresh; A's verdict returned for B is not counted; B assessed afresh fails on its own evidence."""
    rig = Rig()
    a = rig.run("[NAME] wrote this.")
    assert a.protected == {rig.target: "[NAME] wrote this."}

    passed = rig.issued[-1]
    rig.verdict = lambda: passed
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


def test_verdict_naming_a_captured_datum_is_not_counted() -> None:
    """The graph's own datum is not the value a call was handed, so it cannot show which candidate was assessed."""
    rig = Rig()
    rig.verdict = lambda: graph.Assessment(True, rig.target)
    outcome = rig.run("[NAME] wrote this.").outcome(rig.target)
    assert (outcome.qualification, outcome.reason) == ("not_met", "stale_assessment")


def test_verdict_from_an_earlier_candidate_in_the_same_run_is_not_counted() -> None:
    """A verifier that caches by target and runs before and after a rewrite cannot carry its first verdict over."""
    scope = graph.GraphScope()
    target = scope.datum(f"{NAME} wrote this.")
    cache: dict[graph.Datum, graph.Assessment] = {}

    def check(text: str, target: graph.Datum) -> graph.Assessment:
        return cache.setdefault(target, graph.Assessment(True, target))

    def verifier(name: str) -> graph.Operation:
        return graph.Operation.verifier(
            name, check, {"text": "text", "target": "datum"}, checks=("no_name",), subject=("text",)
        )

    leak = graph.Operation("leak", lambda text: text + " " + NAME)
    workflow = graph.Workflow("w", (verifier("early"), leak, verifier("late")), requires=("no_name",))
    outcome = graph.protect(graph.prepare(graph.ProtectionGraph(scope, (target,)), workflow)).outcome(target)
    assert (outcome.qualification, outcome.protected) == ("not_met", False)
    assert outcome.reasons == (graph.Reason("stale_assessment", "no_name", "late"),)


def test_stale_advisory_could_not_assess() -> None:
    rig = Rig(requires=())
    rig.run("[NAME] wrote this.")
    passed = rig.issued[-1]
    rig.verdict = lambda: passed
    outcome = rig.run(f"{NAME} wrote this.").outcome(rig.target)
    assert outcome.advisories == (graph.Advisory("no_name", "check", "could_not_assess", "stale_assessment"),)


def test_phase_scoped_verifier_carries_each_issued_target() -> None:
    scope = graph.GraphScope()
    targets = tuple(scope.datum(t) for t in ("one", "two"))

    def check(text: tuple[str, ...], target: tuple[graph.Datum, ...]) -> list[graph.Assessment]:
        return [graph.Assessment(True, d) for d in target]

    op = graph.Operation(
        "check", check, {"text": "text", "target": "datum"}, {"assessment": "assessment"},
        scope="phase_scoped", checks=("c",), subject=("text",),
    )  # fmt: skip
    workflow = graph.Workflow("w", (op,), requires=("c",))
    result = graph.protect(graph.prepare(graph.ProtectionGraph(scope, targets), workflow))
    assert result.protected == {targets[0]: "one", targets[1]: "two"}


# Freshness is judged by identity, and that limit is documented (reference.md, ``Assessment``): a fresh verdict counts
# only while its ``Assessment`` holds the very ``target`` object the call received. The cases below cover returning,
# pickling, copying and building the verdict in a worker process; the ones that come back stale are the documented limit, not a defect.


def _assess(text: str, target: graph.Datum) -> graph.Assessment:
    """Module level so a process-pool worker can run it."""
    return graph.Assessment(NAME not in text, target, "name_present")


def _protect_with(check: Callable[..., Any], *, phase: bool = False) -> tuple[graph.Datum, graph.ProtectionResult]:
    scope = graph.GraphScope()
    target = scope.datum("[NAME] wrote this.")
    inputs = {"text": "text", "target": "datum"}
    if phase:
        op = graph.Operation(
            "check", check, inputs, {"assessment": "assessment"},
            scope="phase_scoped", checks=("no_name",), subject=("text",),
        )  # fmt: skip
    else:
        op = graph.Operation.verifier("check", check, inputs, checks=("no_name",), subject=("text",))
    workflow = graph.Workflow("w", (op,), requires=("no_name",))
    return target, graph.protect(graph.prepare(graph.ProtectionGraph(scope, (target,)), workflow))


@pytest.mark.parametrize(
    ("through", "qualification", "reasons"),
    [
        pytest.param(lambda a: a, "met", (), id="returned-directly"),
        pytest.param(
            lambda a: pickle.loads(pickle.dumps(a)), "not_met",
            (graph.Reason("stale_assessment", "no_name", "check"),), id="pickle-round-trip",
        ),
        pytest.param(
            copy.deepcopy, "not_met", (graph.Reason("stale_assessment", "no_name", "check"),), id="deepcopy",
        ),
    ],
)  # fmt: skip
def test_fresh_verdict_counts_only_as_the_same_object_documented_limit(
    through: Callable[[graph.Assessment], graph.Assessment], qualification: str, reasons: tuple[graph.Reason, ...]
) -> None:
    """Documented limit: a fresh verdict passed through pickle or deepcopy holds an equal copy of ``target``, not the
    object the call received, so it is reported ``stale_assessment``. Returned directly, it counts."""
    target, result = _protect_with(lambda text, target: through(_assess(text, target)))
    outcome = result.outcome(target)
    assert (outcome.qualification, outcome.reasons) == (qualification, reasons)
    assert result.consistent


def test_verdict_built_in_a_process_pool_worker_is_stale_documented_limit() -> None:
    """Documented limit: an ``Assessment`` built in another process holds an unpickled copy of ``target``, so a
    row-scoped verifier that builds it in a ``ProcessPoolExecutor`` worker reports ``stale_assessment``."""
    with ProcessPoolExecutor(max_workers=1) as pool:
        target, result = _protect_with(lambda text, target: pool.submit(_assess, text, target).result())
    outcome = result.outcome(target)
    assert (outcome.qualification, outcome.protected) == ("not_met", False)
    assert outcome.reasons == (graph.Reason("stale_assessment", "no_name", "check"),)
    assert result.consistent


def test_phase_scoped_verdicts_built_in_a_process_pool_are_stale_documented_limit() -> None:
    """Documented limit: a phase-scoped verifier that builds its assessments in ``ProcessPoolExecutor`` workers gets
    copies of every ``target`` back, so each target reports ``stale_assessment``."""

    def check(text: tuple[str, ...], target: tuple[graph.Datum, ...]) -> list[graph.Assessment]:
        return list(pool.map(_assess, text, target))

    with ProcessPoolExecutor(max_workers=1) as pool:
        target, result = _protect_with(check, phase=True)
    outcome = result.outcome(target)
    assert (outcome.qualification, outcome.protected) == ("not_met", False)
    assert outcome.reasons == (graph.Reason("stale_assessment", "no_name", "check"),)
    assert result.consistent
