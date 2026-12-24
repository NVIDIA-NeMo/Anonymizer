# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lowering as callers see it today: operation names and the declared size of every step shape, and which rule
``prepare`` reports first when a workflow breaks several.

These pin behaviour before the lowering passes are merged; names, size and rejection order must not change.
"""

from __future__ import annotations

from typing import Any

import pytest

import anonymizer.graph as sdk
from anonymizer.engine.graph_core.authoring import (
    Assessor,
    Branch,
    Limits,
    Operation,
    Repair,
    Requests,
    Workflow,
)
from anonymizer.engine.graph_core.execution import PreparedProtection, _size, prepare
from anonymizer.engine.graph_core.public_kernel import GraphRejection, register_kind
from anonymizer.engine.graph_core.session import Session
from tests.graph.helpers import graph, rejected

FINDINGS = sdk.OperationIO("findings", register_kind("pin-findings", tuple))


def _text(name: str, calls: list[str] | None = None) -> Operation:
    def fn(text: str) -> str:
        if calls is not None:
            calls.append(name)
        return text

    return Operation(name, fn)


def _pick(name: str, key: str) -> Operation:
    return Operation(name, lambda text: key, outputs=(sdk.ARM,))


def _find() -> Operation:
    return Operation("find", lambda text: (), outputs=(FINDINGS,))


def _clean() -> Operation:
    return Operation.verifier("clean", lambda text, assess: assess(True), checks=("clean",), subject=(sdk.TEXT,))


def _decide() -> Operation:
    return Operation("decide", lambda findings: "pass", inputs=(FINDINGS,), outputs=(sdk.ARM,))


def _repair(
    name: str,
    n: int,
    *,
    body: tuple[Operation | Workflow | Branch | Repair, ...] = (),
    evaluate: Operation | Workflow | None = None,
) -> Repair:
    ev = evaluate if evaluate is not None else Workflow("ev", (_find(), _clean()))
    return Repair(name, Workflow("body", body or (_text("redact"),)), ev, _decide(), n, findings=FINDINGS)


def _rounds(prefix: str, n: int, evaluate: tuple[str, ...], body: tuple[str, ...] = ("redact",)) -> tuple[str, ...]:
    """The names a Repair at ``prefix`` with bound ``n`` expands to."""
    names: list[str] = []
    for i in range(n + 1):
        at = f"{prefix}/{i}/"
        if i:
            names += [at + b for b in body]
        names += [at + e for e in evaluate]
        if i < n:
            names.append(f"{at}decide")
    return tuple(names)


SHAPES: dict[str, tuple[Workflow, tuple[str, ...]]] = {
    "branch": (
        Workflow(
            "w",
            (
                Branch(
                    "b",
                    _pick("pick", "x"),
                    {"x": Workflow("xw", (_text("one"), _text("two"))), "y": Workflow("yw", ())},
                ),
                _text("after"),
            ),
        ),
        ("b/pick", "b/x/one", "b/x/two", "after"),
    ),
    "nested": (
        Workflow("w", (Workflow("inner", (_text("one"), Workflow("deeper", (_text("two"),)))), _text("three"))),
        ("inner/one", "inner/deeper/two", "three"),
    ),
    "branch_in_branch": (
        Workflow(
            "w",
            (
                Branch(
                    "outer",
                    _pick("pick", "a"),
                    {
                        "a": Workflow(
                            "aw", (Branch("inner", _pick("pick", "p"), {"p": Workflow("pw", (_text("one"),))}),)
                        ),
                        "b": Workflow("bw", (_text("two"),)),
                    },
                ),
            ),
        ),
        ("outer/pick", "outer/a/inner/pick", "outer/a/inner/p/one", "outer/b/two"),
    ),
    "repair_in_branch": (
        Workflow(
            "w",
            (Branch("b", _pick("pick", "fix"), {"keep": Workflow("k", ()), "fix": Workflow("f", (_repair("r", 2),))}),),
        ),
        ("b/pick", *_rounds("b/fix/r", 2, ("find", "clean"))),
    ),
    "repair_in_nested": (
        Workflow("w", (Workflow("inner", (_repair("r", 1),)),)),
        _rounds("inner/r", 1, ("find", "clean")),
    ),
    "branch_in_repair_body": (
        Workflow(
            "w",
            (
                _repair(
                    "r",
                    1,
                    body=(
                        Branch(
                            "b", _pick("pick", "x"), {"x": Workflow("xw", (_text("redact"),)), "y": Workflow("yw", ())}
                        ),
                    ),
                ),
            ),
        ),
        _rounds("r", 1, ("find", "clean"), body=("b/pick", "b/x/redact")),
    ),
    "repair_with_operation_evaluate": (
        Workflow("w", (_repair("r", 2, evaluate=_find()),)),
        _rounds("r", 2, ("find",)),
    ),
    "repair_bound_zero": (
        Workflow("w", (_repair("r", 0),)),
        ("r/0/find", "r/0/clean"),
    ),
    "repair_in_repair_body": (
        Workflow("w", (_repair("outer", 1, body=(_repair("inner", 1),)),)),
        _rounds("outer", 1, ("find", "clean"), body=_rounds("inner", 1, ("find", "clean"))),
    ),
}


@pytest.mark.parametrize("shape", list(SHAPES))
def test_operation_names_of_each_shape(shape: str) -> None:
    w, names = SHAPES[shape]
    g, _ = graph("x")
    assert prepare(g, w).names == names
    assert tuple(n for n, _ in w.flatten()) == names


@pytest.mark.parametrize("shape", list(SHAPES))
def test_declared_size_equals_the_expansion(shape: str) -> None:
    """The size counted before expansion is the number of expanded operations, for every shape."""
    w, names = SHAPES[shape]
    assert _size(w.steps) == len(names)


@pytest.mark.parametrize("shape", list(SHAPES))
def test_the_operation_limit_admits_exactly_the_expansion(shape: str) -> None:
    w, names = SHAPES[shape]
    g, _ = graph("x")
    assert prepare(g, w, limits=Limits(max_operations=len(names))).names == names
    with pytest.raises(GraphRejection) as info:
        prepare(g, w, limits=Limits(max_operations=len(names) - 1))
    assert (info.value.code, info.value.detail) == ("over_limit", "max_operations")


def test_nested_requirements_keep_declared_order_at_every_level() -> None:
    """The invocation's requirements are the outer workflow's, then each nested workflow's own before those nested
    in it, siblings and arms in declared order; a repeated check keeps its first place."""
    deeper = Workflow("deeper", (_text("d"),), requires=("r3", "r1"))
    inner = Workflow("inner", (_text("i"), deeper), requires=("r2",))
    branch = Branch(
        "b",
        _pick("pick", "x"),
        {
            "x": Workflow("xw", (Workflow("xin", (_text("x"),), requires=("r5",)),), requires=("r4",)),
            "y": Workflow("yw", (_text("y"),), requires=("r6", "r2")),
        },
    )
    repair = _repair(
        "r",
        1,
        body=(Workflow("fix", (_text("redact"),), requires=("r8",)),),
        evaluate=Workflow("ev", (_find(), _clean()), requires=("r9",)),
    )
    g, _ = graph("x")
    with pytest.raises(GraphRejection) as info:
        prepare(g, Workflow("w", (inner, branch, repair, _text("last")), requires=("r0",)))
    assert (info.value.code, info.value.detail) == (
        "required_check_not_final",
        "r0, r2, r3, r1, r4, r5, r6, r8, r9",
    )


# ---------------------------------------------------------------- rejection order

# Each defect, in the order prepare reports them, with the code and detail it is reported with.
ORDER: tuple[tuple[str, str, str], ...] = (
    ("partial", "invalid_partial_release", ""),
    ("bare_capabilities", "names_not_tuple", ""),
    ("annotation", "annotation_in_protected", "w"),
    ("size", "over_limit", "max_operations"),
    ("duplicate", "duplicate_operation_name", "op"),
    ("targets", "over_limit", "max_targets"),
    ("capability", "capability_not_admitted", ""),
    ("session", "session_without_resolution", ""),
    ("budget", "hard_budget_without_visibility", ""),
    ("final_kind", "io_kind_conflict", "last.text: text != mentions"),
    ("unbound", "unbound_input", "unbound.nope"),
    ("subject", "verifier_subject_invalid", "loose: undeclared"),
    ("required", "required_check_not_final", "never"),
)


def _attempt(present: frozenset[str], calls: list[str]) -> PreparedProtection:
    """Prepare a two-target workflow carrying each defect in ``present``."""
    g, _ = graph("a", "b")

    def verdict(text: str, assess: Assessor) -> Any:
        calls.append("verifier")
        return assess(True)

    steps: list[Any] = [_text("op", calls)]
    if "annotation" in present:
        steps.append(Workflow("note", (), release="annotation"))
    if "size" in present:
        steps.append(_repair("r", 100))
    if "duplicate" in present:
        steps.append(_text("op", calls))
    if "budget" in present:
        steps.append(Operation("unknown", lambda text: text, requests=Requests.unknown()))
    if "unbound" in present:
        steps.append(Operation("unbound", lambda nope: nope, inputs=(sdk.OperationIO("nope", sdk.TEXT.kind),)))
    steps.append(Operation.verifier("check", verdict, checks=("c",), subject=(sdk.TEXT,)))
    if "subject" in present:
        steps.append(Operation.verifier("loose", verdict, checks=("c2",)))
    if "final_kind" in present:
        steps.append(Operation("last", lambda text: (), outputs=(sdk.OperationIO("text", sdk.MENTIONS.kind),)))
    w = Workflow("w", tuple(steps), requires=("c", "never") if "required" in present else ("c",))
    capabilities: Any = "op" if "bare_capabilities" in present else ("nothing",) if "capability" in present else None
    partial: Any = "yes" if "partial" in present else False
    return prepare(
        g,
        w,
        limits=Limits(max_targets=1) if "targets" in present else None,
        capabilities=capabilities,
        request_budget=10 if "budget" in present else None,
        session=Session(stable_replacements=True) if "session" in present else None,
        partial_release=partial,
    )


@pytest.mark.parametrize("first", range(len(ORDER)), ids=[d for d, _, _ in ORDER])
def test_the_first_rule_broken_is_the_one_reported(first: int) -> None:
    """A workflow breaking this rule and every later one is rejected for this rule, before any callback runs."""
    calls: list[str] = []
    _, code, detail = ORDER[first]
    with pytest.raises(GraphRejection) as info:
        _attempt(frozenset(d for d, _, _ in ORDER[first:]), calls)
    assert info.value.code == code
    if detail:
        assert info.value.detail == detail
    assert calls == []


def test_a_workflow_without_the_defects_is_admitted() -> None:
    calls: list[str] = []
    assert _attempt(frozenset(), calls).names == ("op", "check")
    assert calls == []


def test_rejection_codes_are_distinct_rules() -> None:
    """Each defect alone is reported with its own code, so the order above is not one rule shadowing the rest."""
    for defect, code, _ in ORDER:
        assert rejected(lambda defect=defect: _attempt(frozenset({defect}), [])) == code, defect
