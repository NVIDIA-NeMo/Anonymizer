# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reconciliation as callers see it today: the ledger's order over several targets and operations, and the order of
the reasons a target collects when several causes apply.

These pin behaviour before qualification and release are split apart and before nodes get a per-node record; the
orders must not change.
"""

from __future__ import annotations

from typing import Any

import anonymizer.graph as sdk
from anonymizer.engine.graph_core.authoring import (
    Assessment,
    Assessor,
    Branch,
    Dependency,
    GraphScope,
    Operation,
    OutputGroup,
    ProtectionGraph,
    Workflow,
)
from anonymizer.engine.graph_core.execution import Reason, prepare, protect
from anonymizer.engine.graph_core.public_kernel import CancelToken
from tests.graph.helpers import NAME, graph

# ---------------------------------------------------------------- ledger order


def _two_nodes(fail_on: str = "", cancel: CancelToken | None = None) -> Workflow:
    def first(text: str) -> str:
        if text == fail_on:
            raise ValueError("boom")
        if cancel is not None and text == "a":
            cancel.cancel()
        return text.upper()

    return Workflow("w", (Operation("n1", first), Operation("n2", lambda text: text + "!")))


def test_ledger_is_target_major_while_attempts_are_node_major() -> None:
    g, (a, b) = graph("a", "b")
    result = protect(prepare(g, _two_nodes()))
    assert result.ledger() == (
        (a, "n1", "succeeded"),
        (a, "n2", "succeeded"),
        (b, "n1", "succeeded"),
        (b, "n2", "succeeded"),
    )
    assert [(x.target, x.operation) for x in result.attempts] == [(a, "n1"), (b, "n1"), (a, "n2"), (b, "n2")]


def test_ledger_with_iterations_adds_the_iteration_in_place() -> None:
    g, (a, b) = graph("a", "b")
    result = protect(prepare(g, _two_nodes()))
    assert result.ledger(iterations=True) == tuple((*e, 0) for e in result.ledger())


def test_ledger_entry_for_a_target_and_operation_is_at_its_flat_position() -> None:
    """The facade reads an entry as ``ledger[target_position * len(names) + operation_position]``."""
    g, targets = graph("a", "b", "c")
    result = protect(prepare(g, _two_nodes(fail_on="b")))
    names = result.prepared.names
    ledger = result.ledger()
    assert len(ledger) == len(targets) * len(names)
    for p, t in enumerate(targets):
        for i, name in enumerate(names):
            assert ledger[p * len(names) + i][:2] == (t, name)


def test_ledger_reads_a_failed_targets_later_node_as_blocked() -> None:
    g, (a, b) = graph("a", "b")
    result = protect(prepare(g, _two_nodes(fail_on="a")))
    assert result.ledger() == (
        (a, "n1", "failed"),
        (a, "n2", "blocked"),
        (b, "n1", "succeeded"),
        (b, "n2", "succeeded"),
    )


def test_ledger_reads_never_run_nodes_as_cancelled_after_a_cancel() -> None:
    token = CancelToken()
    g, (a, b) = graph("a", "b")
    result = protect(prepare(g, _two_nodes(cancel=token)), cancel=token)
    assert result.ledger() == (
        (a, "n1", "succeeded"),
        (a, "n2", "cancelled"),
        (b, "n1", "cancelled"),
        (b, "n2", "cancelled"),
    )


# ---------------------------------------------------------------- reasons with several causes


def _verdict(name: str, checks: tuple[str, ...], fn: Any) -> Operation:
    return Operation.verifier(name, fn, checks=checks, subject=(sdk.TEXT,))


def _source_verifier(name: str, check: str) -> Operation:
    """A verifier about the source text, answering ``check``."""
    return Operation.verifier(
        name,
        lambda source, assess: assess(True),
        (sdk.SOURCE,),
        checks=(check,),
        subject=(sdk.SOURCE,),
    )


def _several_causes() -> Workflow:
    """A target that takes the ``keep`` arm, fails one check, cannot be assessed on two, carries a stale verdict on
    one and has no verdict for two; the required checks are listed in an order unlike the verifiers'.

    ``c6`` and ``c0`` are answered for the source text by ``v_src`` and ``v_src0``, which read ``source`` but run only
    on the ``rewrite`` arm: admission counts them, and a target on ``keep`` reaches reconciliation without their
    verdicts. ``c0`` is required by the ``rewrite`` arm's workflow, so the declared order is ``c6, c5, c4, c3, c2,
    c1, c0``: missing checks come out ``c6, c0``, unlike both sorted order and nested-first order."""
    kept: dict[str, Assessor] = {}

    def keep(text: str, assess: Assessor) -> Assessment:
        kept["assess"] = assess
        return assess(True)

    redact = Operation("redact", lambda text: text.replace(NAME, "[NAME]"))
    rewrite = Workflow(
        "rw",
        (redact, _source_verifier("v_src", "c6"), _source_verifier("v_src0", "c0"), _verdict("v6", ("c6", "c0"), keep)),
        requires=("c0",),
    )
    route = Branch(
        "route",
        Operation("pick", lambda text: "keep", outputs=(sdk.ARM,)),
        {"keep": Workflow("k", ()), "rewrite": rewrite},
    )
    steps = (
        route,
        _verdict("v_fail", ("c1",), lambda text, assess: assess(False, "found")),
        _verdict("v_unsure", ("c2", "c3"), lambda text, assess: assess(None, "no_model")),
        _verdict("v_keep", ("c4",), keep),
        _verdict("v_stale", ("c5",), lambda text, assess: kept["assess"](True)),
    )
    return Workflow("w", steps, requires=("c6", "c5", "c4", "c3", "c2", "c1"))


def test_reasons_follow_verifier_order_then_missing_checks_in_required_order() -> None:
    w = _several_causes()
    g, (a,) = graph(f"{NAME} wrote")
    o = protect(prepare(g, w)).outcome(a)
    assert o.qualification == "not_met"
    assert o.reasons == (
        Reason("failed", "c1", "v_fail", "found"),
        Reason("could_not_assess", "c2", "v_unsure", "no_model"),
        Reason("could_not_assess", "c3", "v_unsure", "no_model"),
        Reason("stale_assessment", "c5", "v_stale"),
        Reason("missing", "c6"),
        Reason("missing", "c0"),
    )
    assert o.reason == "missing"


def test_an_inconsistent_invocation_appends_its_reason_last() -> None:
    w = _several_causes()
    unattributed = Operation.verifier("unattributed", lambda text, assess: Assessment(True))
    g, (a,) = graph(f"{NAME} wrote")
    result = protect(prepare(g, Workflow("w", (*w.steps, unattributed), requires=w.requires)))
    o = result.outcome(a)
    assert [r.code for r in o.reasons] == [
        "failed",
        "could_not_assess",
        "could_not_assess",
        "stale_assessment",
        "missing",
        "missing",
        "inconsistent_invocation",
    ]
    assert o.reason == "inconsistent_invocation"
    assert result.summary().reasons == (("inconsistent_invocation", 1),)


def _raise_on_a(text: str) -> str:
    if text == "a":
        raise ValueError("boom")
    return text


def test_a_failed_target_has_its_failure_then_the_inconsistency_and_no_check_reasons() -> None:
    unattributed = Operation.verifier("v", lambda text, assess: Assessment(True), checks=("c",), subject=(sdk.TEXT,))
    g, (a, b) = graph("a", "b")
    result = protect(prepare(g, Workflow("w", (Operation("op", _raise_on_a), unattributed), requires=("c",))))
    assert result.outcome(a).reasons == (Reason("raised"), Reason("inconsistent_invocation"))
    # An unattributed verdict still answers its check; only the inconsistency is reported.
    assert result.outcome(b).reasons == (Reason("inconsistent_invocation"),)


def _met_or_not(*, dependency: bool = False, group: bool = False) -> tuple[Any, Any, Any]:
    """Targets ``ok`` (meets the check) and ``bad`` (fails it), and the result with ``ok`` depending on, or grouped
    with, ``bad``."""
    scope = GraphScope()
    ok, bad = scope.datum("plain"), scope.datum(f"{NAME} wrote")
    g = ProtectionGraph(
        scope,
        (ok, bad),
        dependencies=(Dependency(ok, bad),) if dependency else (),
        groups=(OutputGroup((ok, bad)),) if group else (),
    )
    v = _verdict("v", ("c",), lambda text, assess: assess(NAME not in text, "found"))
    return protect(prepare(g, Workflow("w", (v,), requires=("c",)))), ok, bad


def test_a_met_target_withheld_by_a_dependency_has_one_withheld_reason() -> None:
    result, ok, bad = _met_or_not(dependency=True)
    o = result.outcome(ok)
    assert (o.qualification, o.protected, o.reasons, o.withheld_by) == ("met", False, (Reason("withheld"),), (bad,))
    assert result.outcome(bad).reasons == (Reason("failed", "c", "v", "found"),)
    assert result.outcome(bad).withheld_by == ()


def test_a_met_target_withheld_by_its_group_names_the_failing_member() -> None:
    result, ok, bad = _met_or_not(group=True)
    o = result.outcome(ok)
    assert (o.qualification, o.protected, o.reasons, o.withheld_by) == ("met", False, (Reason("withheld"),), (bad,))
    assert result.outcome(bad).withheld_by == ()


def test_a_not_met_target_depending_on_another_not_met_target_names_no_cause() -> None:
    scope = GraphScope()
    one, two = scope.datum(f"{NAME} one"), scope.datum(f"{NAME} two")
    g = ProtectionGraph(scope, (one, two), dependencies=(Dependency(one, two),))
    v = _verdict("v", ("c",), lambda text, assess: assess(NAME not in text, "found"))
    result = protect(prepare(g, Workflow("w", (v,), requires=("c",))))
    assert result.outcome(one).reasons == (Reason("failed", "c", "v", "found"),)
    assert result.outcome(one).withheld_by == ()


def test_a_met_target_under_annotation_has_one_annotation_reason() -> None:
    g, (a,) = graph("plain")
    v = _verdict("v", ("c",), lambda text, assess: assess(True))
    o = protect(prepare(g, Workflow("w", (v,), release="annotation", requires=("c",)))).outcome(a)
    assert (o.qualification, o.protected, o.reasons) == ("met", False, (Reason("annotation"),))
