# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-target readiness and branches: each target runs its own path, and its final candidate and coverage come
from that path."""

from __future__ import annotations

from typing import Any, Literal

import pytest

import anonymizer.graph as sdk
from anonymizer.engine.graph_core.authoring import Assessor, Branch, Operation, Workflow
from anonymizer.engine.graph_core.execution import prepare, protect
from anonymizer.engine.graph_core.kernel import (
    KBranch,
    KNode,
    KStatus,
    compile_sequence,
    execute,
    initial_state,
    ready,
    run_in_frame,
    step,
    unit_terminal,
)
from anonymizer.engine.graph_core.public_kernel import CancelToken
from tests.graph.helpers import NAME, Recorder, graph, rejected

TEXT = "text"


def _select(rec: Recorder, choose: Any = None) -> Operation:
    def call(text: str) -> str:
        rec.calls.append(("pick", text, 0))
        return choose(text) if choose else ("rewrite" if NAME in text else "keep")

    return Operation("pick", call, outputs=(sdk.ARM,))


def _branch(rec: Recorder, choose: Any = None, rewrite: tuple = ()) -> Branch:
    steps = rewrite or (rec.transform("redact"),)
    return Branch("route", _select(rec, choose), {"keep": Workflow("keep", ()), "rewrite": Workflow("rw", steps)})


def _node(
    name: str, inputs: dict, outputs: dict, scope: Literal["target", "phase_scoped"] = "target", log: list | None = None
) -> KNode:

    def call(**kw: Any) -> Any:
        if log is not None:
            log.append(name)
        if scope == "phase_scoped":
            return [f"{name}" for _ in next(iter(kw.values()))]
        return f"{name}"

    return KNode(name, inputs, outputs, call, scope)


# ---------------------------------------------------------------- readiness


def test_target_advances_while_other_waits() -> None:
    """A legal schedule: A finishes its path while B's predecessor has not run."""
    sel = KNode("pick", {"text": TEXT}, {"arm": "arm"}, lambda text: "slow" if text == "b" else "fast")
    slow = _node("slow", {"text": TEXT}, {"text": TEXT})
    after = _node("after", {"text": TEXT}, {"text": TEXT})
    plan = compile_sequence((KBranch(sel, (("fast", ()), ("slow", (slow,))), ("text",)), after), {"text": TEXT})
    state = initial_state(plan, [{"text": "a"}, {"text": "b"}])
    never = lambda: False
    assert step(plan, state, [(0, 0), (1, 0)], never)
    assert (0, 2) in ready(plan, state)  # A may run "after"; B's "slow" has not run
    assert (1, 2) not in ready(plan, state)
    step(plan, state, [(0, 2)], never)
    assert state.rows[0].status[2] == KStatus.SUCCEEDED
    assert state.rows[1].status[1] == KStatus.PENDING
    step(plan, state, [(1, 1)], never)
    step(plan, state, [(1, 2)], never)
    assert [unit_terminal(r, False) for r in state.rows] == [KStatus.SUCCEEDED] * 2
    assert state.rows[0].status[1] == KStatus.SKIPPED


def test_shared_predecessor_gates_both() -> None:
    """A phase-scoped predecessor is one call over every target reaching it; neither dependent runs before it."""
    log: list[str] = []
    sel = KNode("pick", {"text": TEXT}, {"arm": "arm"}, lambda text: "x" if text == "a" else "y")
    x = _node("x", {"text": TEXT}, {"text": TEXT}, log=log)
    shared = _node("shared", {"text": TEXT}, {"text": TEXT}, "phase_scoped", log)
    dep = _node("dep", {"text": TEXT}, {"text": TEXT}, log=log)
    plan = compile_sequence((KBranch(sel, (("x", (x,)), ("y", ())), ("text",)), shared, dep), {"text": TEXT})
    state = initial_state(plan, [{"text": "a"}, {"text": "b"}])
    step(plan, state, [(0, 0), (1, 0)], lambda: False)
    # B is ready for "shared" but A still has "x" to run: the phase call is not offered yet.
    assert all(n != 2 for _, n in ready(plan, state))
    step(plan, state, [(0, 1)], lambda: False)
    assert {(u, n) for u, n in ready(plan, state)} == {(0, 2), (1, 2)}
    execute(plan, state, lambda: False)
    assert log == ["x", "shared", "dep", "dep"]


# ---------------------------------------------------------------- branches through prepare/protect


def test_branch_selects_arm_per_target() -> None:
    rec = Recorder()
    g, (a, b) = graph("no names here", f"{NAME} wrote this")
    result = protect(prepare(g, Workflow("w", (_branch(rec),))))
    assert result.selections(a) == {"route/pick": "keep"}
    assert result.selections(b) == {"route/pick": "rewrite"}
    assert rec.count("redact") == 1
    assert dict(result.content()) == {a: None, b: "[NAME] wrote this"}
    assert [o.terminal for o in result.outcomes] == ["success", "success"]


def test_unselected_arm_not_failed() -> None:
    rec = Recorder()
    g, (a, _) = graph("plain", f"{NAME}")
    result = protect(prepare(g, Workflow("w", (_branch(rec),))))
    assert (a, "route/rewrite/redact", "skipped") in result.ledger()
    assert all(x.operation != "route/rewrite/redact" for x in result.attempts if x.target == a)
    assert result.outcome(a).terminal == "success"


def test_no_eligible_path() -> None:
    rec = Recorder()
    g, (a, b) = graph("one", "two")
    choose = lambda t: "keep" if t == "one" else "elsewhere"
    result = protect(prepare(g, Workflow("w", (_branch(rec, choose),))))
    assert result.outcome(a).terminal == "success"
    assert result.outcome(b).terminal == "failed"
    assert result.outcome(b).reason == "no_eligible_path"
    assert (b, "route/rewrite/redact", "blocked") in result.ledger()


def test_final_from_selected_path() -> None:
    """Each target's final candidate and coverage come from its own path; a verifier only on the other arm does
    not count, and the planned count is an upper bound over every arm."""
    rec = Recorder()
    g, (a, b) = graph(f"{NAME} once", f"{NAME} twice")
    upper = Operation("upper", lambda text: text + "!")
    rewrite = Workflow("rw", (rec.transform("redact"),))
    shout = Workflow("sh", (upper,))
    pick = _select(rec, lambda t: "rewrite" if "once" in t else "shout")
    w = Workflow(
        "w",
        (Branch("route", pick, {"rewrite": rewrite, "shout": shout}), rec.verifier("verifier")),
        requires=("verifier",),
    )
    p = prepare(g, w)
    result = protect(p)
    assert result.producer(a) == "route/rewrite/redact"
    assert result.producer(b) == "route/shout/upper"
    assert result.outcome(a).protected
    assert result.protected == {a: "[NAME] once"}
    assert result.outcome(b).reasons[0].code == "failed"


def test_required_check_must_be_answerable_on_every_path() -> None:
    rec = Recorder()
    g, _ = graph("x")
    w = Workflow(
        "w",
        (
            Branch(
                "route",
                _select(rec),
                {"keep": Workflow("keep", ()), "rewrite": Workflow("rw", (rec.transform(), rec.verifier()))},
            ),
        ),
        requires=("verifier",),
    )
    assert rejected(lambda: prepare(g, w)) == "required_check_not_final"


def test_branch_declaration_rejections() -> None:
    rec = Recorder()
    assert rejected(lambda: Branch("b", _select(rec), {})) == "invalid_branch"
    assert rejected(lambda: Branch("b", rec.transform(), {"k": Workflow("k", ())})) == "invalid_branch"
    g, _ = graph("x")
    w = Workflow("w", (_branch(rec, rewrite=(Operation("m", lambda text: (), outputs=(sdk.MENTIONS,)),)),))
    bad = Branch(
        "route",
        _select(rec),
        {"a": Workflow("a", ()), "b": Workflow("b", ())},
        outputs=(sdk.OperationIO("mentionz", sdk.TEXT.kind),),
    )
    assert rejected(lambda: prepare(g, Workflow("w", (bad,)))) == "branch_output_unbound"
    assert prepare(g, w).planned_requests.bound == "upper"


def test_branch_local_outputs_do_not_leak() -> None:
    rec = Recorder()
    g, _ = graph("x")
    note = Operation("note", lambda text: "n", outputs=(sdk.OperationIO("note", sdk.TEXT.kind),))
    reader = Operation("reader", lambda note: note, inputs=(sdk.OperationIO("note", sdk.TEXT.kind),))
    w = Workflow("w", (_branch(rec, rewrite=(note,)), reader))
    assert rejected(lambda: prepare(g, w)) == "unbound_input"


def test_accessors_expose_producer() -> None:
    rec = Recorder()
    g, (a, b) = graph("plain", f"{NAME}")
    result = protect(prepare(g, Workflow("w", (rec.transform("first", lambda t: t), _branch(rec)))))
    assert result.producer(a) == "first"
    assert result.producer(b) == "route/rewrite/redact"
    assert result.value(b, producer="first") == NAME
    assert result.producer(a, sdk.SOURCE) is None


def _two_note_writers() -> tuple[Any, Any]:
    """Two operations that each write the non-default output ``note`` beside a pass-through of ``text``."""
    g, (a,) = graph("x")
    first = Operation(
        "first", lambda text: {"text": text, "note": "one"}, outputs=(sdk.TEXT, sdk.OperationIO("note", sdk.TEXT.kind))
    )
    second = Operation(
        "second", lambda text: {"text": text, "note": "two"}, outputs=(sdk.TEXT, sdk.OperationIO("note", sdk.TEXT.kind))
    )
    return protect(prepare(g, Workflow("w", (first, second)))), a


def test_accessors_take_io_by_keyword() -> None:
    result, a = _two_note_writers()
    assert result.value(a, io=sdk.OperationIO("note", sdk.TEXT.kind)) == "two"
    assert result.value(a, io=sdk.OperationIO("note", sdk.TEXT.kind), producer="first") == "one"
    assert result.producer(a, io=sdk.OperationIO("note", sdk.TEXT.kind)) == "second"


@pytest.mark.parametrize("accessor", ["value", "producer"])
def test_accessors_reject_the_old_port_keyword(accessor: str) -> None:
    result, a = _two_note_writers()
    with pytest.raises(TypeError):
        getattr(result, accessor)(a, port="note")


def test_sequence_accessors_unchanged() -> None:
    rec = Recorder()
    g, (a,) = graph(f"{NAME}")
    result = protect(prepare(g, Workflow("w", (rec.transform("t1"), rec.transform("t2")))))
    assert result.producer(a) == "t2"
    assert result.selections(a) == {}
    assert [s for _, _, s in result.ledger()] == ["succeeded", "succeeded"]


def test_cancel_before_arm_dispatch() -> None:
    rec = Recorder()
    g, (a,) = graph(f"{NAME}")
    token = CancelToken()

    def pick(text: str) -> str:
        token.cancel()
        return "rewrite"

    w = Workflow(
        "w",
        (
            Branch(
                "route",
                Operation("pick", pick, outputs=(sdk.ARM,)),
                {"rewrite": Workflow("r", (rec.transform("redact"),))},
            ),
        ),
    )
    result = run_in_frame(protect, prepare(g, w), token=token)
    assert rec.count("redact") == 0
    assert result.outcome(a).terminal == "cancelled"
    assert (a, "route/rewrite/redact", "cancelled") in result.ledger()


@pytest.mark.parametrize("scope", ["target", "phase_scoped"])
def test_selector_scope(scope: str) -> None:
    rec = Recorder()
    g, (a, b) = graph("plain", f"{NAME}")
    if scope == "phase_scoped":
        pick = Operation.phase_scoped(
            "pick", lambda text: ["rewrite" if NAME in t else "keep" for t in text], outputs=(sdk.ARM,)
        )
    else:
        pick = _select(rec)
    w = Workflow(
        "w", (Branch("route", pick, {"keep": Workflow("k", ()), "rewrite": Workflow("r", (rec.transform("redact"),))}),)
    )
    result = protect(prepare(g, w))
    assert result.selections(b) == {"route/pick": "rewrite"}
    assert result.selections(a) == {"route/pick": "keep"}


def test_verifier_inside_arm_counts_only_for_its_candidate() -> None:
    rec = Recorder()
    g, (a, b) = graph("plain", f"{NAME}")

    def check(text: str, assess: Assessor) -> Any:
        return assess(NAME not in text)

    v = Operation.verifier("v", check, checks=("v",), subject=(sdk.TEXT,))
    w = Workflow(
        "w",
        (
            Branch(
                "route",
                _select(rec),
                {
                    "keep": Workflow("k", (Operation.verifier("v0", check, checks=("v",), subject=(sdk.TEXT,)),)),
                    "rewrite": Workflow("r", (rec.transform("redact"), v)),
                },
            ),
        ),
        requires=("v",),
    )
    result = protect(prepare(g, w))
    assert result.outcome(a).protected and result.outcome(b).protected
    assert result.protected == {a: "plain", b: "[NAME]"}


def _check(text: str, assess: Assessor) -> Any:
    return assess(NAME not in text)


def test_evidence_on_a_nested_arm_candidate_does_not_cover_the_source() -> None:
    """A verifier that saw the inner arm's redacted text does not qualify the source text the outer branch passes
    on (``outputs=()``)."""
    g, (a,) = graph(f"{NAME} wrote this")
    redact = Operation("redact", lambda text: text.replace(NAME, "[NAME]"))
    v = Operation.verifier("v", _check, checks=("v",), subject=(sdk.TEXT,))
    inner = Branch(
        "inner",
        Operation("ipick", lambda text: "i1", outputs=(sdk.ARM,)),
        {"i1": Workflow("i1", (redact,)), "i2": Workflow("i2", ())},
    )
    outer = Branch(
        "outer",
        Operation("opick", lambda text: "a1", outputs=(sdk.ARM,)),
        {"a1": Workflow("a1", (inner, v)), "a2": Workflow("a2", ())},
        outputs=(),
    )
    result = protect(prepare(g, Workflow("w", (outer,), requires=("v",))))
    assert result.protected == {}
    assert [r.code for r in result.outcome(a).reasons] == ["missing"]


def test_multi_input_subject_resolves_each_input_on_the_path() -> None:
    """A second subject input that derives from an arm-local candidate does not make the verdict about the source."""
    g, (a,) = graph(f"{NAME} wrote this")
    redact = Operation("redact", lambda text: text.replace(NAME, "[NAME]"))
    n1 = Operation("n1", lambda text: text, outputs=(sdk.OperationIO("note", sdk.TEXT.kind),))
    n2 = Operation("n2", lambda text: text, outputs=(sdk.OperationIO("note", sdk.TEXT.kind),))

    def check(text: str, note: str, assess: Assessor) -> Any:
        return assess(NAME not in note)

    v = Operation.verifier(
        "v",
        check,
        inputs=(sdk.TEXT, sdk.OperationIO("note", sdk.TEXT.kind)),
        checks=("v",),
        subject=(sdk.TEXT, sdk.OperationIO("note", sdk.TEXT.kind)),
    )
    b = Branch(
        "b",
        Operation("pick", lambda text: "a1", outputs=(sdk.ARM,)),
        {"a1": Workflow("a1", (redact, n1)), "a2": Workflow("a2", (n2,))},
        outputs=(sdk.OperationIO("note", sdk.TEXT.kind),),
    )
    result = protect(prepare(g, Workflow("w", (b, v), requires=("v",))))
    assert result.protected == {}
    assert [r.code for r in result.outcome(a).reasons] == ["missing"]


def test_arm_keys_are_checked_at_declaration() -> None:
    rec = Recorder()
    empty = Workflow("e", ())
    assert rejected(lambda: Branch("b", _select(rec), (("k", empty), ("k", empty)))) == "invalid_branch"
    assert rejected(lambda: Branch("b", _select(rec), {"a/b": empty})) == "invalid_branch"
    assert rejected(lambda: Branch("b", _select(rec), {"": empty})) == "invalid_branch"
    assert Branch("b", _select(rec), (("k", empty),)).flatten() == Branch("b", _select(rec), {"k": empty}).flatten()


def test_non_string_selection_has_no_eligible_path() -> None:
    g, (a,) = graph("x")
    pick = Operation("pick", lambda text: 1, outputs=(sdk.ARM,))
    result = protect(prepare(g, Workflow("w", (Branch("b", pick, {"k": Workflow("k", ())}),))))
    assert result.outcome(a).reason == "no_eligible_path"


def test_cancel_between_targets_keeps_a_completed_choice() -> None:
    token = CancelToken()

    def pick(text: str) -> str:
        if text == "one":
            token.cancel()
        return "k"

    other = Workflow("o", (Operation("x", lambda text: text),))
    br = Branch("b", Operation("pick", pick, outputs=(sdk.ARM,)), {"k": Workflow("k", ()), "o": other})
    g, (one, two) = graph("one", "two")
    result = run_in_frame(protect, prepare(g, Workflow("w", (br,))), token=token)
    assert result.selections(one) == {"b/pick": "k"}
    assert (one, "b/o/x", "skipped") in result.ledger()
    assert (two, "b/pick", "cancelled") in result.ledger()


def _source_final_workflows(rec: Recorder) -> list[Workflow]:
    """Two ways a target's final candidate is its source text: no operation outputs ``text``, or the target takes
    an empty arm."""
    keep = Branch(
        "route",
        Operation("pick", lambda text: "keep", outputs=(sdk.ARM,)),
        {"keep": Workflow("keep", ()), "rewrite": Workflow("rw", (rec.transform("redact"),))},
    )
    return [
        Workflow("verify_only", (rec.verifier(),), requires=("verifier",)),
        Workflow("keep_arm", (keep, rec.verifier()), requires=("verifier",)),
    ]


@pytest.mark.parametrize("which", [0, 1], ids=["verifier_only", "empty_arm"])
def test_a_released_source_final_is_available_to_every_read(which: int) -> None:
    rec = Recorder()
    g, (a,) = graph("nothing to hide")
    result = protect(prepare(g, _source_final_workflows(rec)[which]))
    assert result.protected == {a: "nothing to hide"}
    assert result.outcome(a).available
    assert result.content() == ((a, "nothing to hide"),)
    assert result.compose([a]) == "nothing to hide"
    assert result.reconstruct([a], {a: 0}) == "nothing to hide"
    assert result.assemble_regions("<x>", [(1, 2, a)]) == "<nothing to hide>"


@pytest.mark.parametrize("which", [0, 1], ids=["verifier_only", "empty_arm"])
def test_a_failing_source_final_stays_unavailable(which: int) -> None:
    rec = Recorder()
    g, (a,) = graph(f"{NAME} is here")
    result = protect(prepare(g, _source_final_workflows(rec)[which]))
    assert result.protected == {}
    assert not result.outcome(a).available
    assert result.content() == ((a, None),)
    assert rejected(lambda: result.compose([a])) == "unavailable_input"


def test_prepare_is_linear_in_sequential_branches_that_leave_text_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """Arms that all leave ``text`` alone share one alternative, so each branch doubles the paths to the source;
    preparation walks each ``KChoice`` once, not once per path."""
    import time

    from anonymizer.engine.graph_core import evidence as ex

    def chain(n: int) -> Workflow:
        rec = Recorder()
        branches = (Branch(f"b{i}", _select(rec), {"a": Workflow("a", ()), "b": Workflow("b", ())}) for i in range(n))
        return Workflow("w", (*branches, rec.verifier("v")), requires=("v",))

    calls = 0
    real = ex._versions

    def counting(*args: Any) -> Any:
        nonlocal calls
        calls += 1
        assert calls < 200, "unmemoized: about 2**31 calls"
        return real(*args)

    monkeypatch.setattr(ex, "_versions", counting)
    g, _ = graph("x")
    prepare(g, chain(30))
    assert calls > 0
    monkeypatch.undo()
    start = time.perf_counter()
    prepare(g, chain(22))  # unmemoized: about 6 s, in ``_covering``'s walk
    assert time.perf_counter() - start < 1
