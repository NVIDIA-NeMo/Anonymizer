# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from importlib import import_module
from importlib.metadata import version
from typing import TYPE_CHECKING

from anonymizer.engine.constants import COL_TEXT as _COL_TEXT
from anonymizer.engine.constants import DEFAULT_ENTITY_LABELS as _DEFAULT_ENTITY_LABELS

__version__ = version("nemo-anonymizer")
DEFAULT_ENTITY_LABELS: tuple[str, ...] = tuple(_DEFAULT_ENTITY_LABELS)
# The column that holds each record's text in the frame a custom ``detection_workflow`` receives.
TEXT_COLUMN: str = _COL_TEXT

if TYPE_CHECKING:
    from data_designer.config.models import ModelProvider as ModelProvider
    from data_designer.config.run_config import RunConfig as RunConfig

    from anonymizer import graph as graph
    from anonymizer.config.anonymizer_config import (
        AnonymizerConfig,
        AnonymizerInput,
        AugmenterValues,
        Detect,
        EvaluateConfig,
        Rewrite,
        RiskTolerance,
        TextRecord,
        TextRecordsInput,
    )
    from anonymizer.config.regex import (
        BUILTIN_REGEX_LABELS,
        BuiltinRegex,
        RegexCandidate,
        RegexLimits,
        RegexRule,
        RegexValidationResult,
    )
    from anonymizer.config.replace_strategies import Annotate, Hash, Redact, Substitute
    from anonymizer.config.rewrite import PrivacyGoal
    from anonymizer.config.rewrite_review import (
        RewriteEvaluator,
        RewriteFinding,
        RewriteRepair,
        RewriteReview,
        check_source_names,
        mask_source_names,
    )
    from anonymizer.config.validator import EntityDecision, EntityValidator, LLMValidator, ValidationCandidate
    from anonymizer.engine.detection.origins import Origin
    from anonymizer.engine.detection.result import DetectedSpan, DetectorResult, DetectorRow
    from anonymizer.engine.detection.views import ViewRange
    from anonymizer.engine.edits import Edit
    from anonymizer.engine.ndd.context_budget import deployment_budgets
    from anonymizer.engine.ndd.failed_record import FailedRecord
    from anonymizer.engine.ndd.request_size import DeploymentBudget, RequestSize
    from anonymizer.engine.protection_policy import ReviewFinding
    from anonymizer.engine.rewrite.evaluate import PrivacyAttempt
    from anonymizer.engine.rewrite.name_evidence import NameMatch
    from anonymizer.engine.rewrite.review import RewriteRound
    from anonymizer.engine.schemas.detection import ObservationRef
    from anonymizer.engine.value_matching import Leftover, MatchKey
    from anonymizer.interface.anonymizer import Anonymizer as Anonymizer
    from anonymizer.interface.binding import (
        AssessmentInput,
        BoundInput,
        Check,
        DetectionPlan,
        Detector,
        DetectorInput,
        FieldSource,
        Plan,
        Proposal,
        ProposalEntry,
        Proposer,
        bind,
    )
    from anonymizer.interface.bound_run import (
        Association,
        BoundResult,
        CheckResult,
        FieldOccurrence,
        FieldResult,
        Substitution,
    )
    from anonymizer.interface.errors import (
        AnonymizerError,
        AnonymizerIOError,
        InvalidConfigError,
        InvalidDetectorResultError,
        InvalidInputError,
    )
    from anonymizer.interface.factory import (
        GlinerEndpoint,
        NativeGliner,
        NativeRuntime,
        create_anonymizer,
        native_runtime,
    )
    from anonymizer.interface.observation import Observation, ObservedField
    from anonymizer.interface.results import SessionCallChanges
    from anonymizer.interface.rewrite_selection import RewriteComparison, RewriteScore, compare_rewrites
    from anonymizer.interface.trace_records import TraceInput, TraceResult, bind_traces
    from anonymizer.logging import LoggingConfig, configure_logging

_EXPORTS = {
    "RewriteComparison": "anonymizer.interface.rewrite_selection",
    "RewriteScore": "anonymizer.interface.rewrite_selection",
    "compare_rewrites": "anonymizer.interface.rewrite_selection",
    "SessionCallChanges": "anonymizer.interface.results",
    "Edit": "anonymizer.engine.edits",
    "NameMatch": "anonymizer.engine.rewrite.name_evidence",
    "PrivacyAttempt": "anonymizer.engine.rewrite.evaluate",
    "RewriteRound": "anonymizer.engine.rewrite.review",
    "ObservationRef": "anonymizer.engine.schemas.detection",
    "ViewRange": "anonymizer.engine.detection.views",
    "Origin": "anonymizer.engine.detection.origins",
    "RewriteRepair": "anonymizer.config.rewrite_review",
    "RewriteEvaluator": "anonymizer.config.rewrite_review",
    "FieldOccurrence": "anonymizer.interface.bound_run",
    "Substitution": "anonymizer.interface.bound_run",
    "Association": "anonymizer.interface.bound_run",
    "CheckResult": "anonymizer.interface.bound_run",
    "FieldResult": "anonymizer.interface.bound_run",
    "DetectionPlan": "anonymizer.interface.binding",
    "Plan": "anonymizer.interface.binding",
    "Check": "anonymizer.interface.binding",
    "Proposer": "anonymizer.interface.binding",
    "Detector": "anonymizer.interface.binding",
    "ProposalEntry": "anonymizer.interface.binding",
    "FieldSource": "anonymizer.interface.binding",
    "bind": "anonymizer.interface.binding",
    "BoundInput": "anonymizer.interface.binding",
    "Proposal": "anonymizer.interface.binding",
    "DetectorInput": "anonymizer.interface.binding",
    "AssessmentInput": "anonymizer.interface.binding",
    "BoundResult": "anonymizer.interface.bound_run",
    "Observation": "anonymizer.interface.observation",
    "ObservedField": "anonymizer.interface.observation",
    "bind_traces": "anonymizer.interface.trace_records",
    "TraceInput": "anonymizer.interface.trace_records",
    "TraceResult": "anonymizer.interface.trace_records",
    "AnonymizerConfig": "anonymizer.config.anonymizer_config",
    "AnonymizerInput": "anonymizer.config.anonymizer_config",
    "AugmenterValues": "anonymizer.config.anonymizer_config",
    "Detect": "anonymizer.config.anonymizer_config",
    "DeploymentBudget": "anonymizer.engine.ndd.request_size",
    "RequestSize": "anonymizer.engine.ndd.request_size",
    "deployment_budgets": "anonymizer.engine.ndd.context_budget",
    "EvaluateConfig": "anonymizer.config.anonymizer_config",
    "Rewrite": "anonymizer.config.anonymizer_config",
    "RewriteFinding": "anonymizer.config.rewrite_review",
    "RewriteReview": "anonymizer.config.rewrite_review",
    "RiskTolerance": "anonymizer.config.anonymizer_config",
    "TextRecord": "anonymizer.config.anonymizer_config",
    "TextRecordsInput": "anonymizer.config.anonymizer_config",
    "BUILTIN_REGEX_LABELS": "anonymizer.config.regex",
    "BuiltinRegex": "anonymizer.config.regex",
    "RegexCandidate": "anonymizer.config.regex",
    "RegexLimits": "anonymizer.config.regex",
    "RegexRule": "anonymizer.config.regex",
    "RegexValidationResult": "anonymizer.config.regex",
    "Annotate": "anonymizer.config.replace_strategies",
    "Hash": "anonymizer.config.replace_strategies",
    "Redact": "anonymizer.config.replace_strategies",
    "Substitute": "anonymizer.config.replace_strategies",
    "PrivacyGoal": "anonymizer.config.rewrite",
    "EntityDecision": "anonymizer.config.validator",
    "EntityValidator": "anonymizer.config.validator",
    "LLMValidator": "anonymizer.config.validator",
    "ValidationCandidate": "anonymizer.config.validator",
    "AnonymizerError": "anonymizer.interface.errors",
    "AnonymizerIOError": "anonymizer.interface.errors",
    "InvalidConfigError": "anonymizer.interface.errors",
    "InvalidInputError": "anonymizer.interface.errors",
    "InvalidDetectorResultError": "anonymizer.interface.errors",
    "DetectedSpan": "anonymizer.engine.detection.result",
    "DetectorResult": "anonymizer.engine.detection.result",
    "DetectorRow": "anonymizer.engine.detection.result",
    "FailedRecord": "anonymizer.engine.ndd.failed_record",
    "ReviewFinding": "anonymizer.engine.protection_policy",
    "Leftover": "anonymizer.engine.value_matching",
    "MatchKey": "anonymizer.engine.value_matching",
    "LoggingConfig": "anonymizer.logging",
    "check_source_names": "anonymizer.config.rewrite_review",
    "configure_logging": "anonymizer.logging",
    "ModelProvider": "data_designer.config.models",
    "RunConfig": "data_designer.config.run_config",
    "Anonymizer": "anonymizer.interface.anonymizer",
    "GlinerEndpoint": "anonymizer.interface.factory",
    "NativeGliner": "anonymizer.interface.factory",
    "NativeRuntime": "anonymizer.interface.factory",
    "create_anonymizer": "anonymizer.interface.factory",
    "mask_source_names": "anonymizer.config.rewrite_review",
    "native_runtime": "anonymizer.interface.factory",
}


def __getattr__(name: str) -> object:
    if name == "graph":
        value = import_module("anonymizer.graph")
    elif name in _EXPORTS:
        value = getattr(import_module(_EXPORTS[name]), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "SessionCallChanges",
    "Edit",
    "NameMatch",
    "PrivacyAttempt",
    "RewriteRound",
    "RewriteComparison",
    "RewriteScore",
    "compare_rewrites",
    "ObservationRef",
    "ViewRange",
    "Origin",
    "RewriteRepair",
    "RewriteEvaluator",
    "FieldOccurrence",
    "Substitution",
    "Association",
    "CheckResult",
    "FieldResult",
    "DetectionPlan",
    "Plan",
    "Check",
    "Proposer",
    "Detector",
    "ProposalEntry",
    "FieldSource",
    "Anonymizer",
    "AnonymizerConfig",
    "AnonymizerError",
    "AnonymizerInput",
    "AnonymizerIOError",
    "Annotate",
    "AssessmentInput",
    "AugmenterValues",
    "BoundInput",
    "BoundResult",
    "BUILTIN_REGEX_LABELS",
    "BuiltinRegex",
    "DEFAULT_ENTITY_LABELS",
    "DeploymentBudget",
    "Detect",
    "DetectedSpan",
    "DetectorInput",
    "DetectorResult",
    "DetectorRow",
    "EntityDecision",
    "EntityValidator",
    "EvaluateConfig",
    "FailedRecord",
    "GlinerEndpoint",
    "Hash",
    "InvalidConfigError",
    "InvalidDetectorResultError",
    "InvalidInputError",
    "LLMValidator",
    "Leftover",
    "LoggingConfig",
    "MatchKey",
    "ModelProvider",
    "NativeGliner",
    "NativeRuntime",
    "Observation",
    "ObservedField",
    "PrivacyGoal",
    "Proposal",
    "Redact",
    "RegexCandidate",
    "RegexLimits",
    "RegexRule",
    "RegexValidationResult",
    "ReviewFinding",
    "RequestSize",
    "Rewrite",
    "RewriteFinding",
    "RewriteReview",
    "RiskTolerance",
    "RunConfig",
    "Substitute",
    "TEXT_COLUMN",
    "TextRecord",
    "TextRecordsInput",
    "TraceInput",
    "TraceResult",
    "ValidationCandidate",
    "bind",
    "bind_traces",
    "check_source_names",
    "configure_logging",
    "deployment_budgets",
    "create_anonymizer",
    "graph",
    "mask_source_names",
    "native_runtime",
]
