# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A verifier declares exactly ``{"assessment": ASSESSMENT}`` and reads ``assess``; any other layout is rejected at
construction."""

from __future__ import annotations

from typing import Any

import pytest

from anonymizer.engine.graph_core.authoring import (
    ASSESSMENT,
    ASSESSOR,
    TEXT,
    Assessment,
    Assessor,
    GraphScope,
    Operation,
    ProtectionGraph,
    Requests,
    Workflow,
)
from anonymizer.engine.graph_core.execution import prepare, protect
from anonymizer.engine.graph_core.public_kernel import GraphRejection


def _operation(outputs: dict[str, str], fn: Any = lambda text: {}) -> Operation:
    return Operation("odd", fn, {"text": TEXT}, outputs, Requests.none(), checks=("c",), subject=("text",))


@pytest.mark.parametrize(
    "outputs",
    [
        {"evidence": ASSESSMENT, "assessment": TEXT},  # the crash layout: the "assessment" output holds text
        {"assessment": ASSESSMENT, "text": TEXT},  # an extra output beside the assessment
        {"evidence": ASSESSMENT},  # the only assessment output is not named "assessment"
        {"assessment": TEXT},  # named "assessment" but not assessment-kind
    ],
    ids=["evidence-and-text-assessment", "extra-output", "evidence-only", "text-assessment"],
)
def test_nonstandard_verifier_layout_is_rejected_at_construction(outputs: dict[str, str]) -> None:
    with pytest.raises(GraphRejection) as info:
        _operation(outputs)
    assert info.value.code == "verifier_io"
    assert not isinstance(info.value, TypeError)
    assert "odd" in info.value.detail and all(output in info.value.detail for output in outputs)


@pytest.mark.parametrize(
    ("inputs", "outputs"),
    [
        ({"text": TEXT}, {"assessment": ASSESSMENT}),  # a verifier without ``assess``
        ({"text": TEXT, "assess": TEXT}, {"assessment": ASSESSMENT}),  # ``assess`` of another kind
        ({"text": TEXT, "assess": ASSESSOR}, {"text": TEXT}),  # a step that is not a verifier reads ``assess``
    ],
    ids=["verifier-without-assess", "assess-not-assessor", "non-verifier-reads-assess"],
)
def test_assess_is_read_by_verifiers_only(inputs: dict[str, str], outputs: dict[str, str]) -> None:
    with pytest.raises(GraphRejection) as info:
        Operation("odd", lambda **_: None, inputs, outputs)
    assert info.value.code == "verifier_io"
    assert "odd" in info.value.detail and "assess" in info.value.detail


@pytest.mark.parametrize("requires", [(), ("c",)], ids=["advisory", "required"])
@pytest.mark.parametrize("build", ["verifier", "hand-built"])
def test_standard_verifier_layout_constructs_and_runs(build: str, requires: tuple[str, ...]) -> None:
    scope = GraphScope()
    a = scope.datum("hello")

    def check(text: str, assess: Assessor) -> Assessment:
        return assess(True)

    inputs = {"text": TEXT, "assess": ASSESSOR}
    if build == "verifier":
        op = Operation.verifier("v", check, inputs, Requests.none(), checks=("c",), subject=("text",))
    else:
        op = Operation("v", check, inputs, {"assessment": ASSESSMENT}, Requests.none(), checks=("c",),
                       subject=("text",))  # fmt: skip
    assert op.is_verifier
    result = protect(prepare(ProtectionGraph(scope, (a,)), Workflow("w", (op,), requires=requires)))
    outcome = result.outcome(a)
    assert (outcome.terminal, outcome.qualification) == ("success", "met" if requires else "not_assessed")
    assert result.value(a, "assessment", producer="v") == Assessment(True, a)
