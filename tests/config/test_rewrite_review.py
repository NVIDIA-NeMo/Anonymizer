# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import pytest
from pydantic_core import PydanticSerializationError

from anonymizer.config.anonymizer_config import Rewrite
from anonymizer.config.rewrite_review import RewriteFinding, RewriteReview
from anonymizer.engine.graph_core.authoring import GraphScope
from anonymizer.engine.graph_core.span import Span


def _judge(view: RewriteReview) -> RewriteFinding:
    return view.finding(True)


def test_callbacks_are_local_and_do_not_change_the_serialized_default() -> None:
    assert Rewrite.model_validate_json(Rewrite().model_dump_json()) == Rewrite()
    keys = {"preserve", "evaluator", "repair"}
    assert keys.isdisjoint(Rewrite().model_dump())
    assert keys.isdisjoint(Rewrite.model_json_schema()["properties"])
    rewrite = Rewrite(preserve=("Email",), evaluator=_judge)
    assert rewrite.preserve == ("email",)
    with pytest.raises(PydanticSerializationError):
        rewrite.model_dump_json()


async def _async_judge(view: RewriteReview) -> RewriteFinding:
    return view.finding(True)


@pytest.mark.parametrize(
    "options",
    [
        {"preserve": ("email",)},
        {"evaluator": _judge, "preserve": ("Email", "EMAIL")},
        {"evaluator": _judge, "preserve": (" ",)},
        {"evaluator": _async_judge},
        {"evaluator": lambda a, b: True},
        {"evaluator": _judge, "repair": lambda a, b: ""},
        {"repair": lambda a, b, c: ""},
    ],
)
def test_callback_preflight(options: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        Rewrite(**options)


def test_findings_are_scoped_to_the_issued_view() -> None:
    target = GraphScope().datum("Anne a@example.test")
    view = RewriteReview(target, "Iris b@example.test", 0, (Span(0, 4),), (Span(5, 19),))
    finding = view.finding(False, repair=True, source_span=Span(5, 19), candidate_span=Span(5, 19))
    assert view.accepts(finding) and not replace(view).accepts(finding)
    assert not view.accepts(replace(finding, revision=1))
    assert not view.accepts(replace(finding, original=target.text))
    assert finding.original == "a@example.test"
    assert not hasattr(finding.target, "text")
    with pytest.raises(ValueError):
        view.finding(True, repair=True)
    with pytest.raises(ValueError):
        view.finding(False, source_span=Span(0, 4))
    with pytest.raises(ValueError):
        view.finding(False, candidate_span=Span(5, 20))


def test_a_callable_record_is_still_a_local_callback() -> None:
    @dataclass
    class Judge:
        value: str = "local"

        def __call__(self, view: RewriteReview) -> RewriteFinding:
            return view.finding(True)

    with pytest.raises(PydanticSerializationError):
        Rewrite(evaluator=Judge()).model_dump_json()
