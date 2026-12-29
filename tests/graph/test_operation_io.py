# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import assert_type

import anonymizer.graph as g

DIGITS: g.OperationIO[tuple[int, ...]] = g.OperationIO("digits", g.register_kind("digits-test", tuple))


def test_handle_read_and_injected_assessor() -> None:
    scope = g.GraphScope()
    target = scope.datum("123")
    digits = g.Operation("parse", lambda text: tuple(map(int, text)), outputs=(DIGITS,))
    verify = g.Operation.verifier(
        "check", lambda digits, assess: assess(len(digits) == 3), inputs=(DIGITS,), checks=("size",), subject=(DIGITS,)
    )
    workflow = g.Workflow("parse", (digits, verify), requires=("size",))
    result = g.protect(g.prepare(g.ProtectionGraph(scope, (target,)), workflow))
    assert_type(result.value(target, DIGITS), tuple[int, ...] | None)
    assert_type(result.value(target), str | None)
    assert_type(result.value(target, g.CONTEXT), tuple[g.ContextItem[str], ...] | None)
    assert_type(result.value(target, g.context_of(g.REMAINING.kind)), tuple[g.ContextItem[int], ...] | None)
    assert result.value(target, DIGITS) == (1, 2, 3)
    assert result.producer(target, DIGITS) == "parse"
    assert result.outcome(target).qualification == "met"


def test_context_carries_item_kind() -> None:
    scope = g.GraphScope()
    target = scope.datum("hello")
    count = g.REMAINING.kind
    source = g.ContextSource("counts", lambda: [1, 2], 2, kind=count)
    graph = g.ProtectionGraph(scope, (target,), context=(g.ContextScope(target, (source,)),))

    def render(context: tuple[g.ContextItem[int], ...]) -> str:
        assert all(item.kind == count for item in context)
        return str(sum(item.text for item in context))

    assert g.context_of(g.TEXT.kind) is g.CONTEXT
    op = g.Operation("render", render, inputs=(g.context_of(count),))
    assert g.protect(g.prepare(graph, g.Workflow("w", (op,)))).value(target) == "3"


def test_declarations_and_result_reads_refuse_names_and_maps() -> None:
    from typing import Any

    import pytest

    for legacy in ({"text": "text"}, {}, ("text",), "text", [g.TEXT]):
        old: Any = legacy
        for factory in (g.Operation, g.Operation.phase_scoped, g.Operation.verifier):
            with pytest.raises(g.GraphRejection, match="io_not_handle"):
                factory("old", lambda **_: None, inputs=old)
        with pytest.raises(g.GraphRejection, match="io_not_handle"):
            g.Operation("old", lambda **_: None, outputs=old)
    scope = g.GraphScope()
    target = scope.datum("hello")
    graph = g.ProtectionGraph(scope, (target,))
    score = g.OperationIO("score", g.REMAINING.kind)
    op = g.Operation("measure", lambda text: len(text), outputs=(score,))
    result = g.protect(g.prepare(graph, g.Workflow("w", (op,))))
    wrong = g.OperationIO("score", g.TEXT.kind)
    assert result.value(target, score) == 5
    assert result.value(target, wrong) is None
    assert result.value(target, wrong, "measure") is None
    assert result.producer(target, wrong) is None
    name: Any = "score"
    for read in (result.value, result.producer):
        with pytest.raises(g.GraphRejection, match="io_not_handle"):
            read(target, name)


def test_unread_output_kind_must_agree_even_in_a_zero_round_repair() -> None:
    import pytest

    scope = g.GraphScope()
    graph = g.ProtectionGraph(scope, (scope.datum("hello"),))
    number = g.OperationIO("score", g.REMAINING.kind)
    word = g.OperationIO("score", g.TEXT.kind)
    measure = g.Operation("measure", lambda text: len(text), outputs=(number,))
    decide = g.Operation("decide", lambda score: "pass", inputs=(number,), outputs=(g.ARM,))
    other = g.Operation("other", lambda text: text, outputs=(word,))
    body = g.Workflow("body", (other, g.Operation("keep", lambda text: text)))
    repair = g.Repair("repair", body, measure, decide, 0, findings=number)
    for steps in ((measure, other), (repair,)):
        with pytest.raises(g.GraphRejection, match="io_kind_conflict"):
            g.prepare(graph, g.Workflow("w", steps))
