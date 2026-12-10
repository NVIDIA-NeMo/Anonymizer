# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mentions carry exact offsets on their target; mismatched, overlapping or off-target spans are rejected before callbacks."""

from __future__ import annotations

from typing import Any

import pytest

from anonymizer.engine.graph_core.authoring import (
    ContextScope,
    ContextView,
    GraphScope,
    Mention,
    Operation,
    ProtectionGraph,
)
from anonymizer.engine.graph_core.public_kernel import GraphRejection
from tests.graph.helpers import Recorder, run

TEXT = "Alice met Bob."


def test_mention_offsets_reach_the_operation_exactly() -> None:
    scope = GraphScope()
    t = scope.datum(TEXT)
    seen: list[tuple] = []
    op = Operation("op", lambda text, mentions: seen.append(mentions) or text, {"text": "text", "mentions": "mentions"})
    run(ProtectionGraph(scope, (t,), mentions=(Mention(t, 0, 5, "first_name", "Alice"),)), op)
    m = seen[0][0]
    assert (m.start, m.end) == (0, 5)
    assert TEXT[m.start : m.end] == "Alice"


def test_mention_text_not_matching_slice_is_rejected() -> None:
    scope = GraphScope()
    t = scope.datum(TEXT)
    rec = Recorder()
    with pytest.raises(GraphRejection) as info:
        run(ProtectionGraph(scope, (t,), mentions=(Mention(t, 1, 6, "first_name", "Alice"),)), rec.transform())
    assert info.value.code == "mention_slice_mismatch"
    assert rec.count() == 0


def test_overlapping_mentions_are_rejected() -> None:
    scope = GraphScope()
    t = scope.datum(TEXT)
    rec = Recorder()
    overlap = (Mention(t, 0, 5, "first_name"), Mention(t, 3, 9, "other"))
    with pytest.raises(GraphRejection) as info:
        run(ProtectionGraph(scope, (t,), mentions=overlap), rec.transform())
    assert info.value.code == "overlapping_output_ownership"
    assert rec.count() == 0


def test_overlapping_context_views_are_accepted() -> None:
    scope = GraphScope()
    t = scope.datum(TEXT)
    views = ContextScope(t, (ContextView(t, t, 0, 9), ContextView(t, t, 6, 14)))
    g = ProtectionGraph(scope, (t,), mentions=(Mention(t, 0, 5, "first_name"),), context=(views,))
    assert run(g, Recorder().transform()).outcome(t).terminal == "success"


def test_mention_on_context_artifact_is_rejected() -> None:
    scope = GraphScope()
    t = scope.datum(TEXT)
    ctx = scope.datum("Bob met Alice.")
    rec = Recorder()
    with pytest.raises(GraphRejection) as info:
        g = ProtectionGraph(
            scope, (t,), mentions=(Mention(ctx, 8, 13, "first_name"),), context=(ContextScope(t, (ctx,)),)
        )
        run(g, rec.transform())
    assert info.value.code == "mention_not_on_target"
    assert rec.count() == 0


@pytest.mark.parametrize("path", ["declared", "returned"])
def test_a_mention_on_a_copied_datum_is_checked_against_the_target_text(path: str) -> None:
    import dataclasses

    import anonymizer.graph as graph

    scope = graph.GraphScope()
    target = scope.datum("Record QA-7410")
    copy = dataclasses.replace(target, text="QA-7410")
    seen: list[Any] = []

    def mask(text: str, mentions: Any) -> str:
        seen.extend(mentions)
        return "[MASK]"

    masker = graph.Operation("mask", mask, {"text": "text", "mentions": "mentions"})
    mention = graph.Mention(copy, 0, 7, "id", "QA-7410")
    if path == "declared":
        with pytest.raises(graph.GraphRejection) as raised:
            graph.ProtectionGraph(scope, (target,), mentions=(mention,))
        assert raised.value.code == "mention_slice_mismatch"
        accepted = graph.ProtectionGraph(scope, (target,), mentions=(graph.Mention(copy, 7, 14, "id", "QA-7410"),))
        assert accepted.mentions[0].datum is target
        return
    producer = graph.Operation("produce", lambda target: (mention,), {"target": "datum"}, {"mentions": "mentions"})
    result = graph.protect(
        graph.prepare(graph.ProtectionGraph(scope, (target,)), graph.Workflow("w", (producer, masker)))
    )
    assert result.outcome(target).reason == "mention_slice_mismatch"
    right = graph.Mention(copy, 7, 14, "id", "QA-7410")
    producer = graph.Operation("produce", lambda target: (right,), {"target": "datum"}, {"mentions": "mentions"})
    graph.protect(graph.prepare(graph.ProtectionGraph(scope, (target,)), graph.Workflow("w", (producer, masker))))
    assert seen and all(m.datum is target for m in seen)
