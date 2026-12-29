# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a fixed sequence of stages as one kernel invocation."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from anonymizer.engine.graph_core.authoring import (
    GraphScope,
    Limits,
    Operation,
    ProtectionGraph,
    Requests,
    Workflow,
)
from anonymizer.engine.graph_core.execution import ProtectionResult, prepare, protect
from anonymizer.engine.graph_core.ports import TARGET, OperationIO
from anonymizer.engine.graph_core.public_kernel import register_kind

STAGE_DONE = OperationIO("done", register_kind("stage-done", bool, lambda v: v is True))


def run_stages(name: str, stages: Sequence[tuple[str, Callable[[], None]]]) -> ProtectionResult:
    """Run ``stages`` in order as one kernel invocation, each an opaque operation over a single frame target.

    The first error a stage raised is raised, as when the stages were called directly. If an enclosing frame is
    cancelled, the stages not yet started are skipped and the result records the target as cancelled; the caller
    decides what a cancel means for it.
    """

    def operation(stage_name: str, stage: Callable[[], None]) -> Operation:
        def run(target: object) -> bool:
            stage()
            return True

        return Operation(stage_name, run, (TARGET,), (STAGE_DONE,), Requests.opaque())

    scope = GraphScope()
    graph = ProtectionGraph(scope, (scope.datum(""),))
    workflow = Workflow(name, tuple(operation(*stage) for stage in stages))
    limits = Limits(max_operations=len(stages), max_targets=1, max_mentions=0, max_context_items=0)
    result = protect(prepare(graph, workflow, limits=limits))
    for entry in result.state.entries:
        if entry.error is not None:
            raise entry.error
    return result
