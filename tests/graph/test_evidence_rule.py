# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The evidence rule as callers see it today: which verifiers admission counts for any path, which ones count for
the path a target took, the interim rule for outputs beside a text output, and verdicts attributed to no target.

These pin behaviour before admission's rule and the per-path rule become one function; none of it may change.
"""

from __future__ import annotations

from typing import Any

import pytest

import anonymizer.graph as sdk
from anonymizer.engine.graph_core import ports
from anonymizer.engine.graph_core.authoring import (
    Assessment,
    Assessor,
    Branch,
    GraphScope,
    Operation,
    Workflow,
)
from anonymizer.engine.graph_core.execution import PreparedProtection, Reason, prepare, protect
from tests.graph.helpers import NAME, graph, rejected


def _verifier(name: str, reads: str = "text", checks: tuple[str, ...] | None = None) -> Operation:
    """A verifier passing when ``reads`` holds no name, answering the check named after itself unless given."""

    def fn(assess: Assessor, **inputs: str) -> Assessment:
        return assess(NAME not in inputs[reads])

    return Operation.verifier(
        name,
        fn,
        (sdk.OperationIO(reads, sdk.TEXT.kind),),
        checks=(name,) if checks is None else checks,
        subject=(sdk.OperationIO(reads, sdk.TEXT.kind),),
    )


def _covered(p: PreparedProtection) -> set[str]:
    """The names of the verifiers admission counts for some final candidate (``covering_verifiers``)."""
    return {p.names[i] for i in p.covering_verifiers}


def _redact(name: str = "redact") -> Operation:
    return Operation(name, lambda text: text.replace(NAME, "[NAME]"))


# ---------------------------------------------------------------- admission's coverage and the path's


def _two_paths() -> Workflow:
    """Verifiers before, inside and after a branch whose ``keep`` arm leaves the source text final and whose
    ``rewrite`` arm makes ``redact``'s text final. No check is required, so every verdict is advisory."""
    pick = Operation("pick", lambda text: "rewrite" if NAME in text else "keep", outputs=(sdk.ARM,))
    route = Branch(
        "route",
        pick,
        {
            "keep": Workflow("k", (_verifier("v_keep"),)),
            "rewrite": Workflow("rw", (_redact(), _verifier("v_in"), _verifier("v_src", reads="source"))),
        },
    )
    return Workflow("w", (_verifier("v_pre"), route, _verifier("v_after")))


def _counted(result: Any, target: Any) -> set[str]:
    return {a.verifier for a in result.outcome(target).advisories}


def test_admission_counts_each_verifier_about_some_paths_final_candidate() -> None:
    g, _ = graph("plain")
    p = prepare(g, _two_paths())
    assert _covered(p) == {
        "v_pre",
        "route/keep/v_keep",
        "route/rewrite/v_in",
        "route/rewrite/v_src",
        "v_after",
    }


def test_a_verdict_counts_only_on_the_path_whose_final_it_is_about() -> None:
    g, (keep, rewrite) = graph("plain", f"{NAME} wrote")
    result = protect(prepare(g, _two_paths()))
    assert result.selections(keep) == {"route/pick": "keep"}
    assert result.selections(rewrite) == {"route/pick": "rewrite"}
    assert _counted(result, keep) == {"v_pre", "route/keep/v_keep", "v_after"}
    assert _counted(result, rewrite) == {"route/rewrite/v_in", "v_after"}


def test_admission_counts_a_verifier_no_path_can_count() -> None:
    """``v_src`` is about the source text, which is final only on the arm where ``v_src`` does not run: admission
    counts it, no target's path does."""
    g, (keep, rewrite) = graph("plain", f"{NAME} wrote")
    result = protect(prepare(g, _two_paths()))
    p = result.prepared
    counted = _counted(result, keep) | _counted(result, rewrite)
    assert counted < _covered(p)
    assert _covered(p) - counted == {"route/rewrite/v_src"}


def test_producer_names_the_selected_text_operation() -> None:
    g, (plain, rewrite) = graph("plain", f"{NAME} wrote")
    result = protect(prepare(g, _two_paths()))
    assert result.producer(plain) is None
    assert result.producer(rewrite) == "route/rewrite/redact"
    assert protect(prepare(g, Workflow("w", (_verifier("v"),)))).producer(plain) is None
    # Both arms end in a text operation. The selected arm supplies the result.
    pick = Operation("pick", lambda text: "a", outputs=(sdk.ARM,))
    arms = {k: Workflow(k, (Operation(f"t{k}", lambda text: text),)) for k in ("a", "b")}
    p = prepare(g, Workflow("w", (Branch("b", pick, arms),)))
    assert protect(p).producer(plain) == "b/a/ta"


def test_a_required_check_only_an_off_path_verifier_answers_is_rejected() -> None:
    """``v_src`` answers for the source text but not for ``redact``'s, the rewrite path's final candidate."""
    g, _ = graph("plain")
    w = Workflow("w", _two_paths().steps, requires=("v_src",))
    assert rejected(lambda: prepare(g, w)) == "required_check_not_final"


# ---------------------------------------------------------------- the interim rule


def _with_note(note_from_source: bool) -> Operation:
    """A text operation that also outputs ``note``: the source text, or its own redacted text."""

    def fn(text: str) -> dict[str, str]:
        redacted = text.replace(NAME, "[NAME]")
        return {"text": redacted, "note": text if note_from_source else redacted}

    return Operation("redact_note", fn, outputs=(sdk.TEXT, sdk.OperationIO("note", sdk.TEXT.kind)))


@pytest.mark.parametrize("note_from_source", [False, True])
def test_any_output_of_a_text_operation_is_about_the_text_it_emits(note_from_source: bool) -> None:
    """Interim rule: a verdict on ``note`` counts for ``redact_note``'s text, whatever ``note`` holds."""
    g, (a,) = graph(f"{NAME} wrote")
    w = Workflow("w", (_with_note(note_from_source), _verifier("v", reads="note")), requires=("v",))
    result = protect(prepare(g, w))
    assert _covered(result.prepared) == {"v"}
    o = result.outcome(a)
    if note_from_source:
        assert (o.protected, o.reasons) == (False, (Reason("failed", "v", "v"),))
    else:
        assert result.protected == {a: "[NAME] wrote"}


def test_the_interim_rule_holds_on_a_branch_path() -> None:
    """Inside an arm, a verdict on ``note`` counts for the arm's text, the final candidate of that path."""
    g, (a,) = graph(f"{NAME} wrote")
    route = Branch(
        "route",
        Operation("pick", lambda text: "x", outputs=(sdk.ARM,)),
        {"x": Workflow("x", (_with_note(True), _verifier("v", reads="note"))), "y": Workflow("y", (_redact(),))},
    )
    result = protect(prepare(g, Workflow("w", (route, _verifier("v", reads="text")), requires=("v",))))
    p = result.prepared
    assert _covered(p) == {"route/x/v", "v"}
    assert result.outcome(a).reasons == (Reason("failed", "v", "route/x/v"),)


def _summary(reads: str) -> Operation:
    return Operation(
        f"sum_{reads}",
        lambda **kw: kw[reads],
        inputs=(sdk.OperationIO(reads, sdk.TEXT.kind),),
        outputs=(sdk.OperationIO("note", sdk.TEXT.kind),),
    )


def test_an_output_of_another_operation_is_about_what_it_read() -> None:
    """Without a ``text`` output, an operation's outputs derive from its inputs: a summary of the redacted text is
    about it, a summary of the source text is not."""
    g, (a,) = graph(f"{NAME} wrote")

    ok = Workflow("w", (_redact(), _summary("text"), _verifier("v", reads="note")), requires=("v",))
    assert protect(prepare(g, ok)).protected == {a: "[NAME] wrote"}
    off = Workflow("w", (_redact(), _summary("source"), _verifier("v", reads="note")), requires=("v",))
    assert rejected(lambda: prepare(g, off)) == "required_check_not_final"


# ---------------------------------------------------------------- verdicts attributed to no target


def _unattributed(how: str) -> Operation:
    """A verifier whose verdict has no target: built directly, or made by an ``assess`` for a datum outside the
    graph."""
    stranger = GraphScope().datum("elsewhere")

    def fn(text: str, assess: Assessor) -> Assessment:
        return Assessment(True) if how == "direct" else Assessor(stranger)(True)

    return Operation.verifier("v", fn, checks=("v",), subject=(sdk.TEXT,))


@pytest.mark.parametrize("how", ["direct", "foreign_assessor"])
def test_a_verdict_with_no_target_makes_the_invocation_inconsistent(how: str) -> None:
    g, (a, b) = graph("plain", "also plain")
    result = protect(prepare(g, Workflow("w", (_unattributed(how),), requires=("v",))))
    assessment = result.value(a, ports.ASSESSMENT)
    assert assessment is not None and assessment.target is None
    assert not result.consistent
    assert result.protected == {}
    for t in (a, b):
        assert result.outcome(t).qualification == "not_met"
        assert result.outcome(t).reasons == (Reason("inconsistent_invocation"),)


def test_an_advisory_verdict_with_no_target_makes_the_invocation_inconsistent() -> None:
    """Consistency reads every verdict, not only those a required check counts."""
    g, (a,) = graph("plain")
    stray = Operation.verifier("stray", lambda text, assess: Assessment(True))
    result = protect(prepare(g, Workflow("w", (_verifier("v"), stray), requires=("v",))))
    assert _covered(result.prepared) == {"v"}
    assert not result.consistent
    assert result.outcome(a).reasons == (Reason("inconsistent_invocation"),)
