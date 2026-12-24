# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inspection is bounded and content-free: summaries, renderings and measurement records never carry text."""

from __future__ import annotations

from typing import Any

import pytest

import anonymizer.graph as sdk
from anonymizer.engine.graph_core.authoring import Operation, Requests, Workflow
from anonymizer.engine.graph_core.execution import prepare, protect
from anonymizer.engine.graph_core.observe import report_requests
from anonymizer.measurement import MeasurementCollector, measurement_session
from tests.graph.helpers import Recorder, graph, run

CANARY_IN, CANARY_OUT = "CANARYxIN7731", "CANARYxOUT4410"
SLOT = (sdk.SubjectKey("s"), "first_name", CANARY_IN)


def _prepared(text: str, transform: Operation | None = None) -> tuple[Any, Any]:
    g, (a,) = graph(text)
    rec = Recorder()
    t = transform or rec.transform(fn=lambda s: s.replace(CANARY_IN, CANARY_OUT))
    return prepare(g, Workflow("w", (t, rec.verifier(needle=CANARY_IN)))), a


def test_summaries_before_and_after_protect_are_content_free() -> None:
    p, a = _prepared(f"Hello {CANARY_IN}.")
    before = p.summary()
    assert before.operations == ("transform", "verifier")
    assert before.terminals is None
    assert p.summary().budget is None

    r = protect(p)
    text = r.summary().render()
    assert dict(r.summary().terminals or ()) == {"success": 1}
    assert CANARY_IN not in text
    assert CANARY_OUT not in text
    assert dict(r.content())[a] == f"Hello {CANARY_OUT}."

    obs = dict(r.summary().observed)
    planned = before.planned_requests
    assert planned.value in (0, None)
    assert all(v.value == 0 or v.value is None for v in obs.values())
    assert set(obs) >= {"binding", "correction", "retry", "total"}
    assert r.summary().planned_requests == planned


def test_failure_summary_names_reason_without_content() -> None:
    def boom(text: str) -> str:
        raise ValueError(f"cannot handle {text}")

    p, _ = _prepared(f"Hello {CANARY_IN}.", Operation("transform", boom))
    s = protect(p).summary()
    text = s.render()
    assert dict(s.terminals or ()) == {"failed": 1}
    assert dict(s.reasons) == {"raised": 1}
    assert CANARY_IN not in text
    assert CANARY_OUT not in text


def test_rendering_size_does_not_grow_with_input() -> None:
    small = protect(_prepared("x" * 10)[0]).summary().render()
    large = protect(_prepared("x" * 100_000)[0]).summary().render()
    assert len(large) - len(small) <= 64


def _budget(first: int, second: int | None) -> tuple[str | None, str]:
    """Planned 10 (two steps declaring exact 5); ``None`` leaves the second step unreported."""

    def step(n: int | None):
        def call(text: str) -> str:
            if n is not None:
                report_requests(n)
            return text

        return call

    g, _ = graph("x")
    ops = (
        Operation("a", step(first), requests=Requests.exact(5)),
        Operation("b", step(second), requests=Requests.exact(5)),
    )
    s = run(g, *ops).summary()
    return s.budget, s.render()


@pytest.mark.parametrize(
    ("first", "second", "verdict"), [(12, None, "exceeded"), (7, None, "unknown"), (7, 0, "within")]
)
def test_budget_verdict_from_reported_requests(first: int, second: int | None, verdict: str) -> None:
    got, text = _budget(first, second)
    assert got == verdict
    assert f"budget: {got}" in text


def test_measurement_records_are_content_free_and_do_not_change_results() -> None:
    with measurement_session(MeasurementCollector(keep_records=True)) as collector:
        measured = protect(_prepared(f"Hello {CANARY_IN}.")[0])
    stages = [(m["stage"], m["status"], m["schema_version"]) for m in collector.records]
    assert sorted(s for s, _, _ in stages) == ["graph_prepare", "graph_protect", "graph_reconcile"]
    assert all(st == "completed" and v is not None for _, st, v in stages)
    assert all(m["terminal_counts"] == {"success": 1} for m in collector.records if m["stage"] != "graph_prepare")
    for m in collector.records:
        assert CANARY_IN not in repr(m)
        assert CANARY_OUT not in repr(m)
        assert "transform" not in repr(m)

    plain = protect(_prepared(f"Hello {CANARY_IN}.")[0])
    assert plain.content()[0][1] == measured.content()[0][1]
    assert plain.summary() == measured.summary()


def _draft(calls: list[str]) -> sdk.Operation:
    def draft(text: str) -> dict[str, str | tuple[sdk.Decision, ...]]:
        calls.append("draft")
        return {"text": text.replace(CANARY_IN, CANARY_OUT), "assignments": (sdk.Decision(SLOT, CANARY_OUT),)}

    return sdk.Operation("draft", draft, (sdk.TEXT,), (sdk.TEXT, sdk.OperationIO("assignments", sdk.DECISIONS.kind)))


@pytest.mark.parametrize("report", ["absent", "empty", "present"])
def test_stable_text_writer_diagnostic_precedes_callbacks_and_preserves_acceptance(report: str) -> None:
    calls: list[str] = []

    def equivalent(text: str) -> Any:
        calls.append("equivalent")
        if report == "absent":
            return text
        return {"text": text, "decisions": (sdk.Decision(SLOT, "Other"),) if report == "present" else ()}

    outputs = (sdk.TEXT,) if report == "absent" else (sdk.TEXT, sdk.DECISIONS)
    writer = sdk.Operation("equivalent", equivalent, (sdk.TEXT,), outputs)
    g, (target,) = graph(f"Hello {CANARY_IN}")
    session = sdk.Session(stable_replacements=True)
    plan = sdk.prepare(g, sdk.Workflow("w", (_draft(calls), writer)), session=session)
    summary = plan.summary()
    assert calls == []
    assert summary.diagnostics == (
        sdk.InspectionDiagnostic("session_decisions_may_be_stale", "draft", "equivalent", "text"),
    )
    rendered = summary.render()
    assert "warning: session_decisions_may_be_stale; producer: 'draft'; writer: 'equivalent'; exit: text" in rendered
    assert CANARY_IN not in rendered and CANARY_OUT not in rendered

    result = sdk.protect(plan, session=session)
    assert calls == ["draft", "equivalent"]
    assert dict(result.content())[target] == f"Hello {CANARY_OUT}"
    assert result.session_changes.accepted == 1
    assert result.session_changes.ignored == (report == "present")
    assert result.summary().diagnostics == summary.diagnostics


@pytest.mark.parametrize("control", ["disjoint", "scoped", "verifier", "disabled"])
def test_stable_decision_diagnostic_excludes_unrelated_writers(control: str) -> None:
    calls: list[str] = []
    rec = Recorder()
    writer = rec.transform("writer")
    draft = _draft(calls)
    choose = sdk.Operation("choose", lambda text: "left", (sdk.TEXT,), (sdk.ARM,))
    if control == "disjoint":
        steps = (
            sdk.Branch(
                "branch", choose, {"left": sdk.Workflow("left", (draft,)), "right": sdk.Workflow("right", (writer,))}
            ),
        )
    elif control == "scoped":
        branch = sdk.Branch("branch", choose, {"left": sdk.Workflow("left", (writer,))}, outputs=())
        steps = (draft, branch)
    elif control == "verifier":
        steps = (draft, rec.verifier())
    else:
        steps = (draft, writer)
    g, (target,) = graph(CANARY_IN)
    session = sdk.Session(stable_replacements=control != "disabled")
    plan = sdk.prepare(g, sdk.Workflow("w", steps), session=session)
    assert plan.summary().diagnostics == ()
    assert "warning:" not in plan.summary().render()
    assert calls == [] and rec.calls == []
    result = sdk.protect(plan, session=session)
    assert dict(result.content())[target] == CANARY_OUT
    assert session.size == (control != "disabled")


def test_shared_exit_is_checked_on_the_same_arm_and_through_a_later_branch() -> None:
    calls: list[str] = []
    rec = Recorder()
    choose = sdk.Operation("choose", lambda text: "left", (sdk.TEXT,), (sdk.ARM,))
    draft = _draft(calls)
    unrelated = rec.transform("unrelated")
    writer = rec.transform("writer")
    emit = sdk.Branch(
        "emit", choose, {"left": sdk.Workflow("left", (draft,)), "right": sdk.Workflow("right", (unrelated,))}
    )
    revise = sdk.Branch("revise", choose, {"left": sdk.Workflow("left", ()), "right": sdk.Workflow("right", (writer,))})
    g, (target,) = graph(CANARY_IN)
    session = sdk.Session(stable_replacements=True)
    plan = sdk.prepare(g, sdk.Workflow("w", (emit, revise)), session=session)
    assert plan.summary().diagnostics == (
        sdk.InspectionDiagnostic("session_decisions_may_be_stale", "emit/left/draft", "revise/right/writer", "text"),
    )
    assert calls == [] and rec.calls == []
    result = sdk.protect(plan, session=session)
    assert dict(result.content())[target] == CANARY_OUT
    assert session.size == 1


@pytest.mark.parametrize("later_writer", [False, True])
@pytest.mark.parametrize(("limit", "arm"), [(0, "pass"), (1, "pass"), (1, "repair")])
def test_decision_diagnostic_considers_zero_repair_paths(limit: int, arm: str, later_writer: bool) -> None:
    calls: list[str] = []
    rec = Recorder()
    draft = _draft(calls)
    decide = sdk.Operation("decide", lambda text: arm, (sdk.TEXT,), (sdk.ARM,))
    body = sdk.Workflow("body", (rec.transform("repair-writer"), _draft(calls)))
    loop = sdk.Repair("repair", body, rec.verifier(), decide, max_iterations=limit)
    steps = (draft, loop, rec.transform("final-writer")) if later_writer else (draft, loop)
    g, (target,) = graph(CANARY_IN)
    session = sdk.Session(stable_replacements=True)
    plan = sdk.prepare(g, sdk.Workflow("w", steps), session=session)
    assert plan.summary().diagnostics == (
        (sdk.InspectionDiagnostic("session_decisions_may_be_stale", "draft", "final-writer", "text"),)
        if later_writer
        else ()
    )
    assert calls == [] and rec.calls == []
    result = sdk.protect(plan, session=session)
    assert result.iterations(target) == {"repair": int(arm == "repair")}
    assert session.size == (arm == "pass")


def test_fallible_passthrough_keeps_existing_unavailable_result_and_session_state() -> None:
    calls: list[str] = []

    def passthrough(text: str) -> str:
        calls.append("passthrough")
        raise ValueError("unavailable")

    g, (target,) = graph(CANARY_IN)
    session = sdk.Session(stable_replacements=True)
    plan = sdk.prepare(
        g, sdk.Workflow("w", (_draft(calls), sdk.Operation("passthrough", passthrough))), session=session
    )
    assert plan.summary().diagnostics == (
        sdk.InspectionDiagnostic("session_decisions_may_be_stale", "draft", "passthrough", "text"),
    )
    assert calls == []
    result = sdk.protect(plan, session=session)
    assert calls == ["draft", "passthrough"]
    assert not result.outcome(target).available
    assert session.revision == 0


@pytest.mark.parametrize("prior", [True, False])
@pytest.mark.parametrize("reporter", [True, False])
@pytest.mark.parametrize("required", [True, False])
def test_hidden_assignment_can_survive_a_branch(prior: bool, reporter: bool, required: bool) -> None:
    calls: list[str] = []
    rec = Recorder()
    choose = sdk.Operation("choose", lambda text: "left", (sdk.TEXT,), (sdk.ARM,))
    report = sdk.Operation(
        "report",
        lambda text: (sdk.Decision(SLOT, text),),
        (sdk.TEXT,),
        (sdk.DECISIONS,),
    )
    body = (sdk.Operation("edit", lambda text: CANARY_OUT), report) if reporter else (_draft(calls),)
    branch = sdk.Branch("emit", choose, {"left": sdk.Workflow("left", body)}, outputs=())
    start = (sdk.Operation("prior", lambda text: text),) if prior else ()
    steps = (*start, branch, rec.verifier(needle="absent"))
    g, (target,) = graph(CANARY_IN)
    session = sdk.Session(stable_replacements=True)
    workflow = sdk.Workflow("w", steps, requires=("verifier",) if required else ())
    plan = sdk.prepare(g, workflow, session=session)
    name = "emit/left/report" if reporter else "emit/left/draft"
    warning = sdk.InspectionDiagnostic("session_decisions_may_be_stale", name, "prior" if prior else None, "text")
    assert plan.summary().diagnostics == ((warning,) if prior or required else ())
    assert not calls and not rec.calls
    result = sdk.protect(plan, session=session)
    assert result.outcome(target).available == (prior or required)
    if prior or required:
        assert dict(result.content())[target] == CANARY_IN
    assert sdk.Session.restore(session.snapshot()).size == int(prior or required)


def test_reporter_reading_a_shared_join_has_no_conflicting_writer() -> None:
    choose = sdk.Operation("choose", lambda text: "left", (sdk.TEXT,), (sdk.ARM,))
    arms = {arm: sdk.Workflow(arm, (sdk.Operation("write", lambda text: CANARY_OUT),)) for arm in ("left", "right")}
    report = sdk.Operation("report", lambda text: (sdk.Decision(SLOT, text),), (sdk.TEXT,), (sdk.DECISIONS,))
    workflow = sdk.Workflow("w", (sdk.Branch("choose-arm", choose, arms), report))
    g, _ = graph(CANARY_IN)
    session = sdk.Session(stable_replacements=True)
    assert not sdk.prepare(g, workflow, session=session).summary().diagnostics
