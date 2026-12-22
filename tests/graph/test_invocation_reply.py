# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A phase operation's reply that cannot be read fails its targets; it does not escape ``protect``."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from anonymizer import graph


class _RaisingTuple(tuple[str, ...]):
    def __iter__(self) -> Iterator[str]:
        raise RuntimeError("cannot iterate")


class _ShortTuple(tuple[str, ...]):
    def __iter__(self) -> Iterator[str]:
        yield next(tuple.__iter__(self))


class _ListSubclass(list[str]):
    pass


def _run(reply: type) -> graph.ProtectionResult:
    scope = graph.GraphScope()
    targets = (scope.datum("a"), scope.datum("b"))
    data = graph.ProtectionGraph(scope, targets, records=tuple(scope.record((t,)) for t in targets))

    def batch(text: tuple[str, ...]) -> Any:
        return reply(f"{value}!" for value in text)

    workflow = graph.Workflow("w", (graph.Operation.phase_scoped("batch", batch),))
    return graph.protect(graph.prepare(data, workflow))


@pytest.mark.parametrize("reply", [_RaisingTuple, _ShortTuple])
def test_an_unreadable_phase_reply_fails_every_target_as_invalid_output(reply: type) -> None:
    result = _run(reply)
    assert [outcome.reason for outcome in result.outcomes] == ["invalid_output", "invalid_output"]


def test_a_sequence_subclass_of_the_right_length_is_accepted() -> None:
    result = _run(_ListSubclass)
    assert [outcome.terminal for outcome in result.outcomes] == ["success", "success"]
