# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A verifier covers a required check only when every input it declares as its subject derives from the final text."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

import anonymizer.graph as graph
from anonymizer.engine.graph_core import ports

NOTES = graph.register_kind("test-notes", str)
NOTES_PORT = graph.OperationIO("notes", NOTES)
RMAP_PORT = graph.OperationIO("rmap", NOTES)
METRICS = graph.OperationIO("metrics", NOTES)
SOURCE = "Alice wrote this."
calls: list[str] = []


def op(name: str, fn: Callable[..., Any], inputs: ports.Ports, outputs: ports.Ports, **kw: Any) -> Any:
    def call(**inputs: Any) -> Any:
        calls.append(name)
        return fn(**inputs)

    return graph.Operation(name, call, inputs, outputs, **kw)


def notes_of(text: str) -> str:
    return "clean" if "Alice" not in text else "dirty"


draft = op("draft", lambda text: {"text": text.replace("Alice", "[NAME]"), "notes": "clean"}, (graph.TEXT,),
           (graph.TEXT, NOTES_PORT))  # fmt: skip
revise = op("revise", lambda text: text.replace("[NAME]", "Alice"), (graph.TEXT,), (graph.TEXT,))
revise_notes = op("revise", lambda text: {"text": text, "notes": notes_of(text)}, (graph.TEXT,),
                  (graph.TEXT, NOTES_PORT))  # fmt: skip
score = op("score", notes_of, (graph.TEXT,), (NOTES_PORT,))
rescore = op("rescore", lambda text, notes: notes_of(text), (graph.TEXT, NOTES_PORT), (NOTES_PORT,))
make_map = op("make-map", lambda target: "Alice", (graph.TARGET,), (RMAP_PORT,))
apply_map = op("apply", lambda text, rmap: text.replace(rmap, "[NAME]"), (graph.TEXT, RMAP_PORT),
               (graph.TEXT,))  # fmt: skip
constant = op("constant", lambda: "clean", (), (NOTES_PORT,))
odd_text = op("odd", lambda text: "clean", (graph.TEXT,), (graph.OperationIO("text", NOTES),))


def verifier(name: str, inputs: ports.Ports, subject: ports.Ports, check: str = "c") -> Any:
    """Satisfied when the ``notes`` input says clean, else when the ``text`` input holds no name."""

    def check_notes(assess: graph.Assessor, **inputs: Any) -> graph.Assessment:
        calls.append(name)
        ok = inputs["notes"] == "clean" if "notes" in inputs else "Alice" not in str(inputs.get("text", ""))
        return assess(ok)

    return graph.Operation.verifier(name, check_notes, inputs, checks=(check,), subject=subject)


T, N = (graph.TEXT,), (NOTES_PORT,)
REJECT = "required_check_not_final"
INVALID = "verifier_subject_invalid"
CASES: dict[str, Callable[[], tuple[tuple[Any, ...], tuple[str, ...], tuple[str, ...]]]] = {
    # case: (steps, requires, expected (code, detail) or ("admitted", qualification))
    "A": lambda: ((draft, revise, verifier("v", (*N, *T), (NOTES_PORT,))), ("c",), (REJECT, "c")),
    "B": lambda: ((draft, revise_notes, verifier("v", N, (NOTES_PORT,))), ("c",), ("admitted", "met")),
    "b1": lambda: ((draft, score, verifier("v", N, (NOTES_PORT,))), ("c",), ("admitted", "met")),
    "b2": lambda: ((draft, score, revise, verifier("v", N, (NOTES_PORT,))), ("c",), (REJECT, "c")),
    "b3": lambda: ((draft, score, revise, verifier("v", (*N, *T), (NOTES_PORT,))), ("c",), (REJECT, "c")),
    "b4": lambda: ((draft, score, revise, rescore, verifier("v", N, (NOTES_PORT,))), ("c",), ("admitted", "not_met")),
    "c1": lambda: (
        (make_map, apply_map, verifier("v", (*T, RMAP_PORT, graph.SOURCE), (graph.TEXT,))),
        ("c",),
        ("admitted", "met"),
    ),  # fmt: skip
    "c2": lambda: (
        (make_map, apply_map, verifier("v", (*T, RMAP_PORT), (graph.TEXT, RMAP_PORT))),
        ("c",),
        (REJECT, "c"),
    ),
    "f1": lambda: ((draft, verifier("v", T, ())), ("c",), (INVALID, "v: undeclared")),
    "f2": lambda: ((draft, verifier("v", T, (METRICS,))), ("c",), (INVALID, "v.metrics: not an input")),
    "f3": lambda: (
        (draft, verifier("v", (graph.CONTEXT,), (graph.CONTEXT,))),
        ("c",),
        (INVALID, "v.context: about no candidate"),
    ),
    "f4": lambda: (
        (draft, constant, verifier("v", N, (NOTES_PORT,))),
        ("c",),
        (INVALID, "v.notes: about no candidate"),
    ),
    "f8": lambda: ((draft, verifier("v", T, (ports.ASSESS,))), ("c",), (INVALID, "v.assess: about no candidate")),
    "f5": lambda: ((draft, verifier("v", (graph.SOURCE,), (graph.SOURCE,))), ("c",), (REJECT, "c")),
    "f6": lambda: ((draft, verifier("v", T, (graph.TEXT,)), revise), ("c",), (REJECT, "c")),
    "f7": lambda: (
        (op("draft", lambda text: text, T, T, subject=(graph.TEXT,)),),
        (),
        (INVALID, "draft: not a verifier"),
    ),
    "s1": lambda: (
        (
            draft,
            verifier("check-draft", T, (graph.TEXT,), "d"),
            revise_notes,
            verifier("check-final", N, (NOTES_PORT,)),
        ),
        ("c",),
        ("admitted", "met"),
    ),  # fmt: skip
    "s2": lambda: ((verifier("v", T, (graph.TEXT,)),), ("c",), ("admitted", "not_met")),
    # Mentions are about the source text: with no text operation, a verifier of them covers the final candidate.
    "s3": lambda: ((verifier("v", (graph.MENTIONS,), (graph.MENTIONS,)),), ("c",), ("admitted", "met")),
    "g1": lambda: (
        (draft, verifier("v", T, (graph.TEXT,)), odd_text),
        ("c",),
        ("io_kind_conflict", "odd.text: text != test-notes"),
    ),
    # Known hole: the graph checks the declaration, not what the callback reads. This verifier decides on the
    # draft's notes while declaring the final text as its subject, and the revised text with the name is released.
    "x1": lambda: ((draft, revise, verifier("v", (*N, *T), (graph.TEXT,))), ("c",), ("admitted", "met")),
}


@pytest.mark.parametrize("case", CASES)
def test_verifier_subject_decides_coverage(case: str) -> None:
    steps, requires, expected = CASES[case]()
    scope = graph.GraphScope()
    target = scope.datum(SOURCE)
    calls.clear()
    try:
        prepared = graph.prepare(graph.ProtectionGraph(scope, (target,)), graph.Workflow("w", steps, requires=requires))
    except graph.GraphRejection as exc:
        assert (exc.code, exc.detail) == expected
        assert calls == []
        return
    assert ("admitted", graph.protect(prepared).outcome(target).qualification) == expected


def test_verifier_without_checks_or_subject_is_valid_and_not_covering() -> None:
    """s3: a verifier may declare neither ``checks`` nor ``subject``."""
    scope = graph.GraphScope()
    target = scope.datum(SOURCE)
    judge = graph.Operation.verifier("judge", lambda text, assess: assess(True))
    prepared = graph.prepare(graph.ProtectionGraph(scope, (target,)), graph.Workflow("w", (judge,)))
    assert prepared.covering_verifiers == frozenset()
    assert graph.protect(prepared).outcome(target).qualification == "not_assessed"


def _graph() -> graph.ProtectionGraph:
    scope = graph.GraphScope()
    return graph.ProtectionGraph(scope, (scope.datum(SOURCE),))


def _assess(assess: graph.Assessor, text: str) -> graph.Assessment:
    return assess(True)


@pytest.mark.parametrize(
    "build, field",
    [
        # The ignores pin the annotations: if they widen to accept a str, ty reports the ignore as unused.
        (lambda: graph.Operation.verifier("v", _assess, checks="c", subject=(graph.TEXT,)), "checks"),  # ty: ignore[invalid-argument-type]
        (lambda: graph.Operation.verifier("v", _assess, checks=("c",), subject="text"), "subject"),  # ty: ignore[invalid-argument-type]
        (lambda: graph.Operation("v", _assess, checks="c"), "checks"),  # ty: ignore[invalid-argument-type]
        (lambda: graph.Operation("v", _assess, subject="text"), "subject"),  # ty: ignore[invalid-argument-type]
        (lambda: graph.Workflow("w", (), requires="c"), "requires"),  # ty: ignore[invalid-argument-type]
        (lambda: graph.prepare(_graph(), graph.Workflow("w", ()), capabilities="c"), "capabilities"),  # ty: ignore[invalid-argument-type]
    ],
)
def test_bare_string_name_tuple_is_rejected_at_construction(build: Callable[[], Any], field: str) -> None:
    with pytest.raises(graph.GraphRejection) as info:
        build()
    detail = info.value.detail
    assert info.value.code == "names_not_tuple"
    assert f"{field} must be a tuple" in detail
    value = "'text'" if field == "subject" else "'c'"
    assert f"{field}=({value},)" in detail and f"got the string {value}" in detail


def test_list_of_check_names_is_still_accepted() -> None:
    v = graph.Operation.verifier("v", _assess, checks=["c"], subject=(graph.TEXT,))  # ty: ignore[invalid-argument-type]
    assert v.checks == ("c",) and v.subject == (graph.TEXT,)
