# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A verifier declares exactly ``(ports.ASSESSMENT,)`` and reads ``assess``; any other layout is rejected at
construction."""

from __future__ import annotations

from typing import Any

import pytest

import anonymizer.graph as sdk
from anonymizer.engine.graph_core import ports
from anonymizer.engine.graph_core.authoring import (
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


def _operation(outputs: ports.Ports, fn: Any = lambda text: {}) -> Operation:
    return Operation("odd", fn, (sdk.TEXT,), outputs, Requests.none(), checks=("c",), subject=(sdk.TEXT,))


@pytest.mark.parametrize(
    "outputs",
    [
        (
            sdk.OperationIO("evidence", ports.ASSESSMENT.kind),
            sdk.OperationIO("assessment", sdk.TEXT.kind),
        ),  # the crash layout: the "assessment" output holds text
        (ports.ASSESSMENT, sdk.TEXT),  # an extra output beside the assessment
        (sdk.OperationIO("evidence", ports.ASSESSMENT.kind),),  # the only assessment output is not named "assessment"
        (sdk.OperationIO("assessment", sdk.TEXT.kind),),  # named "assessment" but not assessment-kind
    ],
    ids=["evidence-and-text-assessment", "extra-output", "evidence-only", "text-assessment"],
)
def test_nonstandard_verifier_layout_is_rejected_at_construction(outputs: ports.Ports) -> None:
    with pytest.raises(GraphRejection) as info:
        _operation(outputs)
    assert info.value.code == "verifier_io"
    assert not isinstance(info.value, TypeError)
    assert "odd" in info.value.detail and all(output.name in info.value.detail for output in outputs)


@pytest.mark.parametrize(
    ("inputs", "outputs"),
    [
        ((sdk.TEXT,), (ports.ASSESSMENT,)),  # a verifier without ``assess``
        ((sdk.TEXT, sdk.OperationIO("assess", sdk.TEXT.kind)), (ports.ASSESSMENT,)),  # ``assess`` of another kind
        ((sdk.TEXT, ports.ASSESS), (sdk.TEXT,)),  # a step that is not a verifier reads ``assess``
    ],
    ids=["verifier-without-assess", "assess-not-assessor", "non-verifier-reads-assess"],
)
def test_assess_is_read_by_verifiers_only(inputs: ports.Ports, outputs: ports.Ports) -> None:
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

    inputs = (sdk.TEXT, ports.ASSESS)
    if build == "verifier":
        op = Operation.verifier("v", check, (sdk.TEXT,), Requests.none(), checks=("c",), subject=(sdk.TEXT,))
    else:
        op = Operation("v", check, inputs, (ports.ASSESSMENT,), Requests.none(), checks=("c",),
                       subject=(sdk.TEXT,))  # fmt: skip
    assert op.is_verifier
    result = protect(prepare(ProtectionGraph(scope, (a,)), Workflow("w", (op,), requires=requires)))
    outcome = result.outcome(a)
    assert (outcome.terminal, outcome.qualification) == ("success", "met" if requires else "not_assessed")
    assert result.value(a, ports.ASSESSMENT, producer="v") == Assessment(True, a)
