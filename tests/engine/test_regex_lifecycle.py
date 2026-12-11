# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pandas as pd
import pytest
from pydantic import ValidationError

from anonymizer.config.decision import DecisionProfile
from anonymizer.config.regex import BuiltinRegex, RegexRule
from anonymizer.config.replace_strategies import Redact
from anonymizer.engine.constants import (
    COL_ADMISSION_RESULTS,
    COL_ADMITTED_CANDIDATES,
    COL_AUGMENTATION_DETECTION_RESULT,
    COL_DETECTED_ENTITIES,
    COL_FINAL_ENTITIES,
    COL_RAW_DETECTED,
    COL_REGEX_DETECTION_RESULTS,
    COL_REPLACED_TEXT,
    COL_SEED_DETECTION_RESULT,
    COL_TAGGED_TEXT,
    COL_TEXT,
    COL_VALIDATION_INVENTORIES,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.augmentation import augment_row_async
from anonymizer.engine.detection.backend import load_seed_detection_results
from anonymizer.engine.detection.custom_columns import (
    admit_validation_decisions,
    apply_validation_to_seed_entities,
    finalize_entities,
    merge_and_build_candidates,
    parse_detected_entities,
)
from anonymizer.engine.detection.decision.validation import DecisionValidationParams, decision_validate_row_async
from anonymizer.engine.detection.regex_detection import (
    build_regex_detection_results,
    detect_regex_entities,
    resolve_regex_rules,
    validate_exportable_regex_rules,
)
from anonymizer.engine.replace.strategies import apply_local_replace_strategy
from anonymizer.engine.schemas import (
    AdmissionReason,
    AdmissionResults,
    AdmissionStatus,
    AdmittedCandidates,
    AugmentedEntitiesSchema,
    DetectionResult,
    DetectionResultBatch,
    SourceTextRef,
)

# A decision for one candidate: "keep", "drop", or ("reclass", new_label).
Decision = str | tuple[str, str]


def _row(
    text: str,
    rules: list[RegexRule | BuiltinRegex],
    *,
    detector: list[dict[str, Any]] | None = None,
    constrained: list[str] | None = None,
    builtins: bool = False,
) -> dict[str, Any]:
    labels = sorted({rule.label for rule in rules})
    matches = detect_regex_entities(
        text, rules=resolve_regex_rules(labels=labels, builtin_regexes=builtins, rules=[*rules])
    )
    row = {
        COL_TEXT: text,
        RECORD_ID_COLUMN: "synthetic-record",
        COL_RAW_DETECTED: json.dumps({"entities": detector or []}),
        COL_REGEX_DETECTION_RESULTS: [
            result.model_dump(mode="json")
            for result in build_regex_detection_results(
                text=text,
                source_text_ref=SourceTextRef(record_id="synthetic-record", field_id=COL_TEXT),
                matches=matches,
            )
        ],
    }
    return parse_detected_entities(
        row, detection_result_id="r1", source_instance="gliner", regex_constrained_entity_labels=constrained
    )


class _ScriptedDecider:
    """A decision model scripted per candidate, keyed by (span start, proposed label).

    Records here are shorter than the context window, so the marked span's start is its offset in the excerpt.
    Candidates without a scripted decision get ``default``. Recheck requests (keep question only) keep.
    """

    def __init__(self, decisions: dict[tuple[int, str], Decision], default: Decision) -> None:
        self.decisions = decisions
        self.default = default
        self.calls: list[tuple[int, str]] = []

    async def decide(self, http: httpx.AsyncClient, *, state: dict[str, Any], questions: dict[str, Any]) -> dict:
        label = state["detector_label"]
        if "label" not in questions:
            return {"keep": {"noul": 0.9}}
        start = state["excerpt"].index("[[")
        self.calls.append((start, label))
        choice = self.decisions.get((start, label), self.default)
        if isinstance(choice, tuple):
            return {"keep": {"noul": 0.9}, "label": {"probabilities": {choice[1]: 0.9, label: 0.1}}}
        return {"keep": {"noul": 0.9 if choice == "keep" else 0.1}, "label": {"probabilities": {label: 1.0}}}


def _admit(
    row: dict[str, Any],
    decisions: dict[tuple[int, str], Decision] | None = None,
    *,
    default: Decision = "drop",
    allowed: list[str] | None = None,
    excluded: list[str] | None = None,
    constrained: list[str] | None = None,
) -> dict[str, Any]:
    params = DecisionValidationParams(
        profile=DecisionProfile(),
        labels=["token", "organization", "first_name", "full_name"],
        allowed_entity_labels=allowed,
        excluded_entity_labels=excluded or [],
    )
    decider = _ScriptedDecider(decisions or {}, default)
    asyncio.run(decision_validate_row_async(row, params, decider))  # ty: ignore[invalid-argument-type]
    admit_validation_decisions(
        row, allowed_entity_labels=allowed, excluded_entity_labels=excluded, regex_constrained_entity_labels=constrained
    )
    return apply_validation_to_seed_entities(row)


def _finalize(row: dict[str, Any], *, constrained: list[str] | None = None) -> list[dict[str, Any]]:
    merge_and_build_candidates(row)
    finalize_entities(row)
    return row[COL_DETECTED_ENTITIES]["entities"]


@pytest.mark.parametrize("validate_matches", [False, True])
@pytest.mark.parametrize(
    ("label", "text", "expected"),
    [
        ("ipv6", "std::vector<int>; IP:2001:db8::1", "std::vector<int>; IP:[REDACTED_IPV6]"),
        ("url", "Visit `https://example.org/private` now", "Visit `[REDACTED_URL]` now"),
        (
            "credit_debit_card",
            "1001 4111 1111 1111 1111 12/25 CVV 123",
            "1001 [REDACTED_CREDIT_DEBIT_CARD] 12/25 CVV 123",
        ),
        (
            "credit_debit_card",
            "4111 1111 1111 1111 102",
            "[REDACTED_CREDIT_DEBIT_CARD] 102",
        ),
    ],
)
def test_builtin_boundaries_preserve_surrounding_text_through_redaction(
    label: str, text: str, expected: str, validate_matches: bool
) -> None:
    row = _row(
        text,
        [BuiltinRegex(label=label, validate_matches_with_llm=validate_matches, detect_additional_matches=False)],
        builtins=True,
        constrained=[label],
    )
    _admit(row, default="keep", constrained=[label])
    entities = _finalize(row)
    assert len(entities) == 1
    frame = pd.DataFrame({COL_TEXT: [text], COL_FINAL_ENTITIES: [{"entities": entities}]})

    result = apply_local_replace_strategy(frame, strategy=Redact())

    assert result[COL_REPLACED_TEXT].tolist() == [expected]


@pytest.mark.parametrize("validate_matches", [False, True])
@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("value", ["https://a.example.org/x", "https://example.org", "www.example.org/private"])
def test_builtin_url_redaction_preserves_nested_json_escapes(value: str, depth: int, validate_matches: bool) -> None:
    payload = {"u": value, "e": "ops@example.org"}
    text = json.dumps(payload)
    expected = json.dumps({**payload, "u": "[REDACTED_URL]"})
    for _ in range(depth - 1):
        text = json.dumps({"msg": text})
        expected = json.dumps({"msg": expected})
    row = _row(
        text,
        [BuiltinRegex(label="url", validate_matches_with_llm=validate_matches, detect_additional_matches=False)],
        builtins=True,
        constrained=["url"],
    )
    _admit(row, default="keep", constrained=["url"])
    entities = _finalize(row)
    start = text.index(value)
    assert [(entity["value"], entity["start_position"], entity["end_position"]) for entity in entities] == [
        (value, start, start + len(value))
    ]
    frame = pd.DataFrame({COL_TEXT: [text], COL_FINAL_ENTITIES: [{"entities": entities}]})

    result = apply_local_replace_strategy(frame, strategy=Redact())

    output = result[COL_REPLACED_TEXT].iloc[0]
    assert output == expected
    decoded = json.loads(output)
    for _ in range(depth - 1):
        decoded = json.loads(decoded["msg"])
    assert decoded == {**payload, "u": "[REDACTED_URL]"}


@pytest.mark.parametrize(
    ("value", "origins"),
    [
        ("4111 1111 1111 1111", {"regex_builtin", "regex_user"}),
        ("4111-1111 1111-1111", {"regex_user"}),
    ],
)
def test_exportable_permissive_card_rule_preserves_independent_origins(value: str, origins: set[str]) -> None:
    custom_rule = RegexRule(
        label="credit_debit_card",
        pattern=r"(?<![0-9])(?:[0-9][ -]?){12,18}[0-9](?![0-9])",
        validator="nemo-anonymizer.credit-card-luhn.v1",
        validate_matches_with_llm=False,
    )
    restored = RegexRule.model_validate_json(custom_rule.model_dump_json())
    validate_exportable_regex_rules([restored], active_labels=["credit_debit_card"])
    row = _row(
        value,
        [BuiltinRegex(label="credit_debit_card", validate_matches_with_llm=False), restored],
        builtins=True,
    )

    _admit(row)

    candidates = AdmittedCandidates.model_validate(row[COL_ADMITTED_CANDIDATES]).candidates
    assert len(candidates) == 1
    assert {origin.source_kind for origin in candidates[0].accepted_origins} == origins
    entities = _finalize(row)
    assert [(entity["value"], entity["start_position"], entity["end_position"]) for entity in entities] == [
        (value, 0, len(value))
    ]


@pytest.mark.parametrize("decision", ["keep", "drop"])
def test_direct_regex_and_detector_claims_are_admitted_independently(decision: str) -> None:
    row = _row(
        "allow:ABC deny:ABC",
        [RegexRule(label="token", pattern=r"(?<=allow:)ABC", validate_matches_with_llm=False)],
        detector=[{"text": "ABC", "label": "token", "start": 6, "end": 9, "score": 0.8}],
    )
    _admit(row, {(6, "token"): decision})
    inventories = row[COL_VALIDATION_INVENTORIES]
    assert len(inventories) == 1
    # The detector's span, and the uncovered repeat of its value (dropped by the decision model).
    assert [
        (entry["observation_ref"]["detection_result_id"], entry["start_position"])
        for entry in inventories[0]["entries"]
    ] == [("r1", 6), ("r3", 15)]
    candidates = AdmittedCandidates.model_validate(row[COL_ADMITTED_CANDIDATES]).candidates
    assert len(candidates) == 1
    assert {origin.source_kind for origin in candidates[0].accepted_origins} == (
        {"regex_user", "initial_detector"} if decision == "keep" else {"regex_user"}
    )
    assert [(entity["start_position"], entity["end_position"]) for entity in _finalize(row)] == [(6, 9)]


@pytest.mark.parametrize(
    ("label", "value"),
    [
        ("credit_debit_card", "4111 1111 1111 1111"),
        ("email", "synthetic@example.org"),
        ("ipv4", "192.0.2.10"),
        ("ipv6", "2001:db8::1"),
        ("mac_address", "00:1A:2B:3C:4D:5E"),
        ("url", "https://example.org/private"),
    ],
)
@pytest.mark.parametrize("validate_matches", [False, True])
@pytest.mark.parametrize("decision", ["keep", "drop"])
@pytest.mark.parametrize("excluded", [False, True])
def test_builtin_validation_and_exclusion_admission(
    label: str, value: str, validate_matches: bool, decision: str, excluded: bool
) -> None:
    text = f"Start {value} end"
    row = _row(
        text,
        [BuiltinRegex(label=label, validate_matches_with_llm=validate_matches, detect_additional_matches=False)],
        builtins=True,
        constrained=[label],
    )
    _admit(
        row,
        default=decision,
        allowed=[label],
        excluded=[label] if excluded else [],
        constrained=[label],
    )
    entities = _finalize(row)
    expected = not excluded and (not validate_matches or decision == "keep")
    assert [(e["value"], e["label"], e["start_position"], e["end_position"]) for e in entities] == (
        [(value, label, len("Start "), len("Start ") + len(value))] if expected else []
    )
    inventories = row[COL_VALIDATION_INVENTORIES]
    # The helper injects matches before policy filtering; admission must still
    # reject excluded labels, even if a validator returned "keep" for them.
    assert sum(len(inventory["entries"]) for inventory in inventories) == int(validate_matches)


@pytest.mark.parametrize(("allowed", "excluded"), [(None, ["token"]), (["organization"], []), ([], [])])
def test_direct_regex_policy_is_enforced_without_validation_inventories(
    allowed: list[str] | None, excluded: list[str]
) -> None:
    row = _row("ABC", [RegexRule(label="token", pattern="ABC", validate_matches_with_llm=False)])
    _admit(row, allowed=allowed, excluded=excluded)
    assert row[COL_VALIDATION_INVENTORIES] == []
    assert _finalize(row) == []
    assert row[COL_ADMISSION_RESULTS]["results"][0]["reason"] == "ineligible_label"


def test_overlapping_rules_keep_independent_decisions_until_reconciliation() -> None:
    row = _row(
        "John Doe", [RegexRule(label="full_name", pattern="John Doe"), RegexRule(label="first_name", pattern="John")]
    )
    _admit(row, {(0, "first_name"): "keep", (0, "full_name"): "drop"})
    entries = row[COL_VALIDATION_INVENTORIES][0]["entries"]
    assert [entry["value"] for entry in entries] == ["John", "John Doe"]
    # The decision model judges each overlapping alternative on its own; reconciliation picks among the kept ones.
    assert {entry["conflict_group_id"] for entry in entries} == {None}
    assert [(entity["value"], entity["label"]) for entity in _finalize(row)] == [("John", "first_name")]


def test_duplicate_rules_are_not_coalesced_before_their_decisions() -> None:
    row = _row("ABC", [RegexRule(label="token", pattern="ABC"), RegexRule(label="token", pattern="A.C")])
    batch = load_seed_detection_results(row)
    assert len(batch.observations) == 2
    assert len({observation.ref for observation in batch.observations}) == 2
    _admit(row, default="keep")
    entries = row[COL_VALIDATION_INVENTORIES][0]["entries"]
    assert len({json.dumps(entry["observation_ref"], sort_keys=True) for entry in entries}) == 2
    candidate = AdmittedCandidates.model_validate(row[COL_ADMITTED_CANDIDATES]).candidates[0]
    assert len(candidate.lineage) == len(candidate.accepted_origins) == 2
    assert len(_finalize(row)) == 1


@pytest.mark.parametrize("regex_decision", ["keep", "drop", "reclass"])
def test_constrained_reclassification_requires_accepted_unchanged_regex_evidence(regex_decision: str) -> None:
    row = _row(
        "ABC",
        [RegexRule(label="token", pattern="ABC", detect_additional_matches=False)],
        detector=[{"text": "ABC", "label": "organization", "start": 0, "end": 3}],
        constrained=["token"],
    )
    decisions: dict[tuple[int, str], Decision] = {
        (0, "organization"): ("reclass", "token"),
        (0, "token"): ("reclass", "organization") if regex_decision == "reclass" else regex_decision,
    }
    _admit(row, decisions, constrained=["token"])
    admissions = AdmissionResults.model_validate(row[COL_ADMISSION_RESULTS]).results
    detector_admission = next(result for result in admissions if result.observation_ref.detection_result_id == "r1")
    assert detector_admission.status is (
        AdmissionStatus.accepted if regex_decision == "keep" else AdmissionStatus.rejected
    )
    if regex_decision != "keep":
        assert detector_admission.reason is AdmissionReason.missing_regex_evidence
    _finalize(row, constrained=["token"])


def test_regex_constrained_gate_runs_before_overlap_selection() -> None:
    row = _row(
        "ABC DEF",
        [RegexRule(label="token", pattern="ABC", detect_additional_matches=False, validate_matches_with_llm=False)],
        detector=[
            {"text": "ABC DEF", "label": "organization", "start": 0, "end": 7},
            {"text": "DEF", "label": "first_name", "start": 4, "end": 7},
        ],
        constrained=["token"],
    )
    _admit(row, {(0, "organization"): ("reclass", "token"), (4, "first_name"): "keep"}, constrained=["token"])
    assert [(entity["value"], entity["label"]) for entity in _finalize(row, constrained=["token"])] == [
        ("ABC", "token"),
        ("DEF", "first_name"),
    ]


def test_accepted_direct_regex_uses_existing_same_span_source_priority() -> None:
    row = _row(
        "ABC",
        [RegexRule(label="token", pattern="ABC", validate_matches_with_llm=False)],
        detector=[{"text": "ABC", "label": "organization", "start": 0, "end": 3, "score": 0.99}],
    )
    _admit(row, {(0, "organization"): "keep"})
    assert [(entity["value"], entity["label"], entity["source"]) for entity in _finalize(row)] == [
        ("ABC", "token", "regex_user")
    ]
    assert "NAGROUP" not in row[COL_TAGGED_TEXT]


def test_detection_batch_rejects_duplicate_result_ids_and_mixed_sources() -> None:
    row = _row("ABC", [])
    result = DetectionResult.model_validate(row[COL_SEED_DETECTION_RESULT])
    with pytest.raises(ValidationError, match="IDs must be unique"):
        DetectionResultBatch(results=(result, result))
    other = result.model_copy(
        update={
            "detection_result_id": "other",
            "source_view": result.source_view.model_copy(
                update={"source_text_ref": SourceTextRef(record_id="another-record", field_id=COL_TEXT)}
            ),
        }
    )
    with pytest.raises(ValidationError, match="same source view"):
        DetectionResultBatch(results=(result, other))


class _Augmenter:
    def __init__(self, entities: list[dict[str, str]]) -> None:
        self.entities = entities
        self.calls = 0

    def generate(self, **kwargs: Any) -> tuple[AugmentedEntitiesSchema, list[Any]]:
        self.calls += 1
        return AugmentedEntitiesSchema.model_validate({"entities": self.entities}), []

    async def agenerate(self, **kwargs: Any) -> tuple[AugmentedEntitiesSchema, list[Any]]:
        return self.generate(**kwargs)


@pytest.mark.parametrize("validate_matches", [False, True])
def test_augmentation_cannot_bypass_regex_only_scope_and_records_rejection(validate_matches: bool) -> None:
    row = _row(
        "allow:ABC deny:ABC",
        [
            RegexRule(
                label="token",
                pattern=r"(?<=allow:)ABC",
                validate_matches_with_llm=validate_matches,
                detect_additional_matches=False,
            )
        ],
        constrained=["token"],
    )
    model = _Augmenter(
        [
            {
                "value": "ABC",
                "label": "token",
                "context_before": "allow:",
                "context_after": " deny:ABC",
                "reason": "identifier",
            },
            {"value": "ABC", "label": "token", "context_before": "deny:", "context_after": "", "reason": "identifier"},
        ]
    )
    kwargs: dict[str, Any] = {
        "row": row,
        "prompt_template": "Find identifiers.",
        "model_alias": "test-model",
        "facade": model,
    }
    asyncio.run(augment_row_async(**kwargs))
    # The decision model keeps both augmenter occurrences; the regex-only scope still rejects the one without
    # regex evidence at admission.
    _admit(row, default="keep", constrained=["token"])
    admissions = [
        result
        for result in AdmissionResults.model_validate(row[COL_ADMISSION_RESULTS]).results
        if result.observation_ref.detection_result_id == "r2"
    ]
    assert [result.status for result in admissions] == [AdmissionStatus.accepted, AdmissionStatus.rejected]
    assert admissions[1].reason is AdmissionReason.missing_regex_evidence
    assert [(entity["start_position"], entity["end_position"]) for entity in _finalize(row)] == [(6, 9)]
    assert model.calls == 1


def test_disabled_augmentation_still_publishes_empty_lifecycle() -> None:
    row = _row("ABC", [RegexRule(label="token", pattern="ABC", validate_matches_with_llm=False)])
    model = _Augmenter([])
    kwargs: dict[str, Any] = {
        "row": row,
        "prompt_template": "unused",
        "model_alias": "test-model",
        "facade": model,
        "enabled": False,
    }
    asyncio.run(augment_row_async(**kwargs))
    _admit(row)
    assert model.calls == 0
    assert DetectionResult.model_validate(row[COL_AUGMENTATION_DETECTION_RESULT]).observations == ()
    assert [entity["value"] for entity in _finalize(row)] == ["ABC"]
