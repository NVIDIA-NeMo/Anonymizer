# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Admission shared by authored stock workflows and the SDK entry points."""

from __future__ import annotations

from anonymizer.config.anonymizer_config import AnonymizerConfig, Detect
from anonymizer.config.replace_strategies import Substitute
from anonymizer.engine.graph_core.session import Session
from anonymizer.interface.binding import BoundInput, Plan, PlanSource
from anonymizer.interface.errors import InvalidConfigError
from anonymizer.interface.observation import same_policy
from anonymizer.interface.trace_records import TraceInput


def validate_plan(plan: Plan[PlanSource]) -> None:
    """Reject ambiguous declarations before dispatch, including manually constructed plans."""
    if (
        not isinstance(plan, Plan)
        or not isinstance(plan.data, (BoundInput, TraceInput))
        or not isinstance(plan.detect, Detect)
    ):
        raise InvalidConfigError("Expected a detection policy and a bound or trace plan.")
    if plan.config is None:
        if plan.check is None or plan.proposer is not None or not isinstance(plan.data, BoundInput):
            raise InvalidConfigError("An assessment requires bound fields and a check without a proposer.")
        return
    if not isinstance(plan.config, AnonymizerConfig) or plan.check is not None:
        raise InvalidConfigError("A protection plan cannot also declare an assessment check.")
    if (plan.config.replace is None) == (plan.config.rewrite is None):
        raise InvalidConfigError("A protection plan requires exactly one strategy.")
    if not same_policy(plan.detect, plan.config.detect):
        raise InvalidConfigError("The plan and protection config must use the same detection policy.")
    if isinstance(plan.data, TraceInput) and (plan.detector is not None or plan.proposer is not None):
        raise InvalidConfigError("Custom callbacks require bound fields.")
    if plan.proposer is not None and not isinstance(plan.config.replace, Substitute):
        raise InvalidConfigError("A custom proposer requires Substitute.")


def resolve_session(config: AnonymizerConfig, session: object) -> Session | None:
    """Resolve the effective Session independently of the selected runner."""
    if session is not None and not isinstance(session, Session):
        raise InvalidConfigError(f"session must be a Session from anonymizer.graph, not {type(session).__name__}.")
    if isinstance(config.replace, Substitute) and config.replace.consistency == "session":
        if session is None:
            return Session(stable_replacements=True)
        if not session.mode.stable_replacements:
            raise InvalidConfigError(
                "replace.consistency is 'session', but the session passed has stable_replacements off; pass "
                "Session(stable_replacements=True), or no session for a fresh one."
            )
    if session is not None and session.mode.stable_replacements and config.replace is None:
        raise InvalidConfigError(
            "Rewrite cannot take a stable Session. Use a replace strategy, or run Rewrite without a stable Session."
        )
    return session
