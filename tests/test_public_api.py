# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

import anonymizer
from anonymizer import BUILTIN_REGEX_LABELS, BuiltinRegex
from anonymizer.config.regex import BUILTIN_REGEX_LABELS as CONFIG_BUILTIN_REGEX_LABELS
from anonymizer.engine.detection.regex_detection import resolve_regex_rules


def test_builtin_regex_labels_are_an_immutable_public_reexport() -> None:
    assert "BUILTIN_REGEX_LABELS" in anonymizer.__all__
    assert BUILTIN_REGEX_LABELS is CONFIG_BUILTIN_REGEX_LABELS
    assert isinstance(BUILTIN_REGEX_LABELS, tuple)
    assert len(BUILTIN_REGEX_LABELS) == len(set(BUILTIN_REGEX_LABELS))


@pytest.mark.parametrize("label", BUILTIN_REGEX_LABELS)
def test_public_builtin_labels_can_configure_builtin_rules(label: str) -> None:
    assert BuiltinRegex(label=label).label == label


def test_public_builtin_labels_have_registered_recognizers() -> None:
    rules = resolve_regex_rules(labels=list(BUILTIN_REGEX_LABELS), builtin_regexes=True, rules=[])
    assert {rule.label for rule in rules} == set(BUILTIN_REGEX_LABELS)
    assert all(rule.validator_id is not None for rule in rules)


PUBLIC_NAMES = {
    "Anonymizer",
    "AnonymizerConfig",
    "AnonymizerError",
    "AnonymizerInput",
    "AnonymizerIOError",
    "Annotate",
    "FieldSource",
    "ProposalEntry",
    "Detector",
    "Proposer",
    "Check",
    "Plan",
    "DetectionPlan",
    "FieldResult",
    "CheckResult",
    "Association",
    "Substitution",
    "FieldOccurrence",
    "RewriteEvaluator",
    "RewriteRepair",
    "Origin",
    "ViewRange",
    "ObservationRef",
    "RewriteRound",
    "RewriteComparison",
    "RewriteScore",
    "compare_rewrites",
    "PrivacyAttempt",
    "NameMatch",
    "Edit",
    "SessionCallChanges",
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
    "mask_source_names",
    "configure_logging",
    "deployment_budgets",
    "create_anonymizer",
    "graph",
    "native_runtime",
}


def test_all_is_exactly_the_public_names() -> None:
    assert set(anonymizer.__all__) == PUBLIC_NAMES
    assert len(anonymizer.__all__) == len(PUBLIC_NAMES)
    for name in PUBLIC_NAMES:
        getattr(anonymizer, name)


def test_augmenter_values_is_a_public_reexport_unset_by_default() -> None:
    from anonymizer import AugmenterValues, Detect

    assert "AugmenterValues" in anonymizer.__all__
    assert [member.value for member in AugmenterValues] == ["protect", "validate"]
    assert Detect().augmenter_values is None
    assert Detect().resolve().augmenter_values is AugmenterValues.PROTECT
