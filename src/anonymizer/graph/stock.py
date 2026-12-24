# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Author additions to the SDK's stock bound workflows without exposing a second execution path."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import anonymizer
from anonymizer.engine.graph_core.authoring import Dependency, Operation, ProtectionGraph, Workflow
from anonymizer.engine.graph_core.execution import frame_limits, prepare
from anonymizer.engine.graph_core.public_kernel import GraphRejection
from anonymizer.engine.graph_core.session import Session
from anonymizer.engine.graph_core.stock import StockInspection, _extend, _inspect, _validate, unbound

if TYPE_CHECKING:
    from anonymizer.engine.graph_core.admission import PreparedProtection
    from anonymizer.interface.binding import BoundInput, Plan


@dataclass(frozen=True, repr=False)
class StockWorkflow:
    """A reusable bound protection plan with additional required final-text checks."""

    plan: Plan[BoundInput]
    verifiers: tuple[Operation, ...] = ()

    def __post_init__(self) -> None:
        from anonymizer.config.replace_strategies import Annotate
        from anonymizer.interface.binding import BoundInput
        from anonymizer.interface.errors import InvalidConfigError
        from anonymizer.interface.plan_admission import validate_plan

        validate_plan(self.plan)
        if (
            not isinstance(self.plan.data, BoundInput)
            or self.plan.config is None
            or isinstance(self.plan.config.replace, Annotate)
        ):
            raise InvalidConfigError("A stock workflow requires a bound protection plan.")
        graph = self.plan.data.graph
        if graph.context or graph.mentions or graph.groups:
            raise InvalidConfigError("Stock recipes cannot add context, mentions or output groups.")
        # Keep declared policy stable even when a caller edits the original Detect lists.
        detect = self.plan.detect._snapshot()
        config = self.plan.config.model_copy(update={"detect": detect})
        object.__setattr__(self, "plan", replace(self.plan, detect=detect, config=config))
        object.__setattr__(self, "verifiers", tuple(self.verifiers))
        for operation in self.verifiers:
            _validate(operation)

    def depend(self, *dependencies: Dependency) -> StockWorkflow:
        """Require the named prerequisites for release, retaining the bound target identities."""
        if not all(isinstance(dep, Dependency) for dep in dependencies):
            raise GraphRejection("invalid_stock_dependency")
        data = self.plan.data
        graph = replace(data.graph, dependencies=(*data.graph.dependencies, *dependencies))
        return replace(self, plan=replace(self.plan, data=replace(data, graph=graph)))

    def verify(self, operation: Operation) -> StockWorkflow:
        """Require each of a target verifier's checks in addition to the stock requirements."""
        return replace(self, verifiers=(*self.verifiers, operation))

    def _extend(self, graph: ProtectionGraph, workflow: Workflow) -> Workflow:
        if self.plan.data.graph is not graph:
            raise RuntimeError("Unexpected stock graph")
        return _extend(workflow, self.verifiers)

    def inspect(
        self, *, session: Session | None = None, observation: anonymizer.Observation | None = None
    ) -> StockInspection:
        """Inspect declarations and supplied evidence. Execution also checks the consuming client."""
        from anonymizer.interface.bound_run import BoundCall
        from anonymizer.interface.errors import InvalidConfigError
        from anonymizer.interface.plan_admission import resolve_session, validate_plan

        validate_plan(self.plan)
        config = self.plan.config
        assert config is not None
        BoundCall.validate(self.plan.data, config, self.plan.detector, self.plan.proposer)
        session = resolve_session(config, session)
        if observation is not None:
            from anonymizer.interface.observation import inspect_observation

            if config.rewrite is not None:
                raise InvalidConfigError("Rewrite cannot reuse an observation.")
            inspect_observation(observation, self.plan)
        return _inspect(
            self._prepare(session),
            reuses_observation=observation is not None,
            require_bound=self.plan.data._require_bound,
        )

    def _prepare(self, session: Session | None) -> PreparedProtection:
        """Admit the validated binding before effects, building descriptions only on inspection."""
        from anonymizer.engine.detection.detect_step import detection_operation
        from anonymizer.engine.replace.route import ReplacementRoute
        from anonymizer.engine.rewrite.review import local_review
        from anonymizer.engine.rewrite.rewrite_workflow import rewrite_workflow

        config = self.plan.config
        assert config is not None
        detect = detection_operation(unbound)
        if config.rewrite is not None:
            workflow = rewrite_workflow(unbound, config.rewrite.evaluation, detect, local=local_review(config.rewrite))
        else:
            assert config.replace is not None
            workflow = ReplacementRoute.stock(config.replace).workflow(detect, session)
        graph = self.plan.data.graph
        workflow = self._extend(graph, workflow)
        return prepare(graph, workflow, limits=frame_limits(graph, workflow), session=session)
