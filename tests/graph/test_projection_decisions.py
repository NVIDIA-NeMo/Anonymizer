# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Graph decisions stay visible while delivery controls Session acceptance."""

from __future__ import annotations

from collections.abc import Callable

import pytest

import anonymizer.graph as g
from anonymizer.engine.graph_core.run import _Projection
from tests.graph.test_repair_session import FINDINGS, decide, evaluate
from tests.graph.test_session import SLOT, build, changes, check


def _writer(
    emit: Callable[[g.Datum], tuple[g.Decision, ...]],
) -> g.Operation:
    def write(text: str, target: g.Datum) -> dict:
        return {"text": text, "decisions": emit(target)}

    return g.Operation("stock-writer", write, (g.TEXT, g.TARGET), (g.TEXT, g.DECISIONS))


def _protect(
    graph: g.ProtectionGraph,
    session: g.Session,
    *steps: g.Operation | g.Branch | g.Repair,
    required: str = "c",
) -> g.ProtectionResult:
    workflow = g.Workflow("w", steps, requires=(required,))
    return g.protect(g.prepare(graph, workflow, session=session), session=session)


def test_visible_decisions_settle_only_on_delivery_in_target_order() -> None:
    graph, (first, second, third) = build("same", "same", "same")
    session = g.Session(stable_replacements=True)
    projection = _Projection(graph, session)
    values = {first: "Hidden", second: "First", third: "Other"}
    writer = _writer(lambda target: (g.Decision(SLOT, values[target]),))
    with projection.collecting():
        projected = _protect(graph, session, writer, check())
    for target, value in values.items():
        assert projected.value(target, g.DECISIONS) == (g.Decision(SLOT, value),)
    assert projected.session_changes == changes()
    assert session.size == 0
    assert projection.accept({third, second}) == changes(1, 0, 0, 1)
    assert g.Session.restore(session.snapshot())._view().lookup(SLOT) == "First"
    with pytest.raises(RuntimeError, match="Missing graph projection"):
        projection.accept({first})


@pytest.mark.parametrize("failed_check", [True, False])
def test_no_acceptance_for_protection_or_delivery_withheld_siblings(
    failed_check: bool,
) -> None:
    scope = g.GraphScope()
    targets = (scope.datum("good"), scope.datum("bad"))
    graph = g.ProtectionGraph(scope, targets, records=(scope.record(targets),))
    session = g.Session(stable_replacements=True)
    projection = _Projection(graph, session)
    writer = _writer(lambda _: (g.Decision(SLOT, "New"),))

    with projection.collecting():
        result = _protect(
            graph,
            session,
            writer,
            check(satisfied=lambda text: not failed_check or text == "good"),
        )
    assert len(result.protected) == (0 if failed_check else 2)
    assert projection.accept({targets[0]}) == changes()
    assert session.size == 0


@pytest.mark.parametrize("overwrite", [True, False])
def test_authority_is_the_actual_writer_even_when_text_is_equal(
    overwrite: bool,
) -> None:
    graph, (target,) = build("same")
    session = g.Session(stable_replacements=True)
    projection = _Projection(graph, session)
    writer = _writer(lambda _: (g.Decision(SLOT, "First"),))
    pick = g.Operation("pick", lambda text: "over" if overwrite else "leave", outputs=(g.ARM,))
    passthrough = g.Operation("over", lambda text: text)
    branch = g.Branch(
        "branch",
        pick,
        {"over": g.Workflow("over", (passthrough,)), "leave": g.Workflow("leave", ())},
    )
    with projection.collecting():
        result = _protect(graph, session, writer, branch, check())
    assert result.protected == {target: "same"}
    assert projection.accept({target}) == (changes() if overwrite else changes(1))


def test_an_entered_repair_excludes_even_a_protected_final_writer() -> None:
    graph, (target,) = build("Alice")
    session = g.Session(stable_replacements=True)
    projection = _Projection(graph, session)
    writer = _writer(lambda _: (g.Decision(SLOT, "New"),))
    cleanup = g.Operation("cleanup", lambda text: text.replace("Alice", "New"))
    repair = g.Repair("fix", g.Workflow("body", (cleanup,)), evaluate(), decide, 1, findings=FINDINGS)
    with projection.collecting():
        result = _protect(graph, session, repair, writer, check())
    assert result.protected == {target: "New"}
    assert result.iterations(target) == {"fix": 1}
    assert projection.accept({target}) == changes()


def test_cancellation_prevents_acceptance() -> None:
    graph, (target,) = build("same")
    session = g.Session(stable_replacements=True)
    projection = _Projection(graph, session)
    writer = _writer(lambda _: (g.Decision(SLOT, "New"),))
    cancel = g.CancelToken()

    def cancel_after_write(text: str) -> bool:
        cancel.cancel()
        return True

    workflow = g.Workflow("w", (writer, check(satisfied=cancel_after_write)), requires=("c",))
    with projection.collecting():
        result = g.protect(g.prepare(graph, workflow, session=session), session=session, cancel=cancel)
    assert result.state.cancelled
    assert projection.accept({target}) == changes()
    assert session.size == 0


def test_direct_workflow_keeps_its_eager_decision_output() -> None:
    graph, (target,) = build("same")
    session = g.Session(stable_replacements=True)
    decisions = (g.Decision(SLOT, "New"),)
    result = _protect(graph, session, _writer(lambda _: decisions), check())
    assert result.value(target, g.DECISIONS) == decisions
    assert result.session_changes == changes(1)
