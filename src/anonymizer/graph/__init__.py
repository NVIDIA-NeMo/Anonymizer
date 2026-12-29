# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public graph authoring and local execution.

Declare datums and the relations between them, compose operations into a workflow, call :func:`prepare` to
admit the workflow before any operation runs, then call :func:`protect` to run it synchronously on the calling
thread. The kernel registers the kinds ``text``, ``mentions``, ``context[text]``, ``datum``, ``assessment``,
``assessor``, ``session-view``, ``decisions``, ``identities`` and ``record``; callers register any other kind their
operations produce with :func:`register_kind`. A :class:`Session` passed as ``session=`` keeps assignments across
calls.
"""

from __future__ import annotations

from anonymizer.engine.graph_core.admission import InspectionDiagnostic
from anonymizer.engine.graph_core.authoring import (
    Assessment,
    Assessor,
    Branch,
    ContextScope,
    ContextSource,
    ContextView,
    Datum,
    Dependency,
    GraphScope,
    Identity,
    Limits,
    Mention,
    Operation,
    OutputGroup,
    ProtectionGraph,
    Record,
    RecordRef,
    Repair,
    Requests,
    Workflow,
)
from anonymizer.engine.graph_core.execution import (
    Advisory,
    Attempt,
    InspectionSummary,
    PreparedProtection,
    ProtectionResult,
    Reason,
    TargetOutcome,
    prepare,
    protect,
)
from anonymizer.engine.graph_core.ports import (
    ARM,
    CONTEXT,
    DECISIONS,
    IDENTITIES,
    MENTIONS,
    RECORD,
    REMAINING,
    SESSION,
    SOURCE,
    TARGET,
    TEXT,
    OperationIO,
    context_of,
)
from anonymizer.engine.graph_core.public_kernel import CancelToken, GraphRejection, Kind, register_kind
from anonymizer.engine.graph_core.session import (
    Decision,
    Session,
    SessionMode,
    SessionSnapshot,
    SessionView,
    SubjectKey,
)
from anonymizer.engine.graph_core.span import Span
from anonymizer.engine.graph_core.stock import StockInspection, StockStep
from anonymizer.engine.graph_core.values import ContextItem
from anonymizer.graph.stock import StockWorkflow

__all__ = [
    "TEXT",
    "SOURCE",
    "MENTIONS",
    "CONTEXT",
    "TARGET",
    "SESSION",
    "IDENTITIES",
    "RECORD",
    "DECISIONS",
    "ARM",
    "REMAINING",
    "OperationIO",
    "context_of",
    "ContextItem",
    "Advisory",
    "Assessment",
    "Assessor",
    "Attempt",
    "Branch",
    "CancelToken",
    "ContextScope",
    "ContextSource",
    "ContextView",
    "Datum",
    "Decision",
    "Dependency",
    "GraphRejection",
    "GraphScope",
    "Identity",
    "InspectionDiagnostic",
    "InspectionSummary",
    "Kind",
    "Limits",
    "Mention",
    "Operation",
    "OutputGroup",
    "PreparedProtection",
    "ProtectionGraph",
    "ProtectionResult",
    "Reason",
    "Record",
    "RecordRef",
    "Repair",
    "Requests",
    "Session",
    "SessionMode",
    "SessionSnapshot",
    "SessionView",
    "Span",
    "StockInspection",
    "StockStep",
    "StockWorkflow",
    "SubjectKey",
    "TargetOutcome",
    "Workflow",
    "prepare",
    "protect",
    "register_kind",
]
