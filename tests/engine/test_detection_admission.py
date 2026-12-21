# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import inspect
import logging

import pytest
from pydantic import ValidationError

from anonymizer.engine.detection.admission import (
    _apply_regex_label_eligibility,
    apply_validation_admission,
)
from anonymizer.engine.schemas import (
    AdmissionReason,
    AdmissionResult,
    AdmissionResults,
    AdmissionRoute,
    AdmissionStatus,
    DetectionResult,
    EffectiveLabelPolicy,
    Observation,
    ObservationRef,
    RawValidationDecisionSchema,
    SourceTextRef,
    SourceView,
    ValidationChoice,
    ValidationInventoryEntry,
    ValidationRequestDecisionSet,
    ValidationRequestDecisionSets,
    ValidationRequestInventory,
)


def _source_ref() -> SourceTextRef:
    return SourceTextRef(record_id="record-1", field_id="text")


def _observation(
    observation_id: str,
    value: str,
    label: str,
    start: int,
    end: int,
    *,
    route: AdmissionRoute = AdmissionRoute.llm_validation,
) -> Observation:
    return Observation(
        detection_result_id="r1",
        observation_id=observation_id,
        source_text_ref=_source_ref(),
        value=value,
        label=label,
        start_position=start,
        end_position=end,
        source_kind="initial_detector",
        source_instance="gliner-pii-detector",
        admission_route=route,
        native_score=0.9,
    )


def _detection_result(text: str, observations: tuple[Observation, ...]) -> DetectionResult:
    return DetectionResult(
        detection_result_id="r1",
        source_view=SourceView(
            source_text_ref=_source_ref(),
            start_position=0,
            end_position=len(text),
        ),
        source_kind="initial_detector",
        source_instance="gliner-pii-detector",
        observations=observations,
    )


def _inventory(text: str, observations: tuple[Observation, ...]) -> ValidationRequestInventory:
    return ValidationRequestInventory(
        request_id="validation-request-1",
        source_text_ref=_source_ref(),
        context_view=SourceView(
            source_text_ref=_source_ref(),
            start_position=0,
            end_position=len(text),
        ),
        source_context=text,
        effective_label_policy=EffectiveLabelPolicy(),
        entries=tuple(
            ValidationInventoryEntry(
                alias=f"c{index}",
                observation_ref=ObservationRef(
                    detection_result_id=observation.detection_result_id,
                    observation_id=observation.observation_id,
                ),
                value=observation.value,
                label=observation.label,
                start_position=observation.start_position,
                end_position=observation.end_position,
            )
            for index, observation in enumerate(observations, start=1)
        ),
    )


def test_validation_decisions_produce_one_terminal_admission_per_observation() -> None:
    text = "Alice 123 Seattle Carol May"
    observations = (
        _observation("o1", "Alice", "first_name", 0, 5),
        _observation("o2", "123", "account_number", 6, 9),
        _observation("o3", "Seattle", "country", 10, 17),
        _observation("o4", "Carol", "first_name", 18, 23),
        _observation("o5", "May", "first_name", 24, 27),
    )
    inventory = _inventory(text, observations)
    decisions = ValidationRequestDecisionSets(
        responses=(
            ValidationRequestDecisionSet(
                request_id=inventory.request_id,
                decisions=(
                    RawValidationDecisionSchema(id="c1", decision=ValidationChoice.keep),
                    RawValidationDecisionSchema(id="c2", decision=ValidationChoice.drop),
                    RawValidationDecisionSchema(
                        id="c3",
                        decision=ValidationChoice.reclass,
                        proposed_label="city",
                    ),
                    RawValidationDecisionSchema(
                        id="c4",
                        decision=ValidationChoice.reclass,
                        proposed_label="   ",
                    ),
                    RawValidationDecisionSchema(id="wrong-request-alias", decision=ValidationChoice.drop),
                ),
            ),
        )
    )

    results = apply_validation_admission(
        effective_label_policy=EffectiveLabelPolicy(),
        detection_result=_detection_result(text, observations),
        inventories=(inventory,),
        decision_sets=decisions,
    )

    assert [(item.status, item.effective_label, item.reason) for item in results] == [
        (AdmissionStatus.accepted, "first_name", AdmissionReason.validator_keep),
        (AdmissionStatus.rejected, None, AdmissionReason.validator_drop),
        (AdmissionStatus.accepted, "city", AdmissionReason.validator_reclass),
        (
            AdmissionStatus.fallback_protected,
            "first_name",
            AdmissionReason.unusable_reclass_fallback,
        ),
        (
            AdmissionStatus.fallback_protected,
            "first_name",
            AdmissionReason.missing_decision_fallback,
        ),
    ]


def test_the_validator_score_is_carried_into_each_admission_result() -> None:
    text = "Alice 123 Seattle Carol May Bob"
    observations = (
        _observation("o1", "Alice", "first_name", 0, 5),
        _observation("o2", "123", "account_number", 6, 9),
        _observation("o3", "Seattle", "country", 10, 17),
        _observation("o4", "Carol", "first_name", 18, 23),
        _observation("o5", "May", "first_name", 24, 27),
        _observation("o6", "Bob", "first_name", 28, 31),
    )
    inventory = _inventory(text, observations)
    decisions = ValidationRequestDecisionSets(
        responses=(
            ValidationRequestDecisionSet(
                request_id=inventory.request_id,
                decisions=(
                    RawValidationDecisionSchema(id="c1", decision=ValidationChoice.keep, score=0.9),
                    RawValidationDecisionSchema(id="c2", decision=ValidationChoice.drop, score=0.1),
                    RawValidationDecisionSchema(
                        id="c3", decision=ValidationChoice.reclass, proposed_label="city", score=0.7
                    ),
                    RawValidationDecisionSchema(
                        id="c4", decision=ValidationChoice.reclass, proposed_label=" ", score=0.4
                    ),
                    RawValidationDecisionSchema(id="c6", decision=ValidationChoice.keep, score="bad"),
                ),
            ),
        )
    )

    results = apply_validation_admission(
        effective_label_policy=EffectiveLabelPolicy(),
        detection_result=_detection_result(text, observations),
        inventories=(inventory,),
        decision_sets=decisions,
    )

    assert [(item.reason, item.score) for item in results] == [
        (AdmissionReason.validator_keep, 0.9),
        (AdmissionReason.validator_drop, 0.1),
        (AdmissionReason.validator_reclass, 0.7),
        (AdmissionReason.unusable_reclass_fallback, 0.4),
        (AdmissionReason.missing_decision_fallback, None),
        (AdmissionReason.validator_keep, None),
    ]


def test_the_score_survives_the_label_eligibility_rebuild() -> None:
    text = "Seattle"
    observations = (_observation("o1", "Seattle", "country", 0, 7),)
    inventory = _inventory(text, observations).model_copy(
        update={"effective_label_policy": EffectiveLabelPolicy(excluded_labels=("country",))}
    )
    decisions = ValidationRequestDecisionSets(
        responses=(
            ValidationRequestDecisionSet(
                request_id=inventory.request_id,
                decisions=(RawValidationDecisionSchema(id="c1", decision=ValidationChoice.keep, score=0.8),),
            ),
        )
    )

    (result,) = apply_validation_admission(
        effective_label_policy=inventory.effective_label_policy,
        detection_result=_detection_result(text, observations),
        inventories=(inventory,),
        decision_sets=decisions,
    )

    assert (result.reason, result.score) == (AdmissionReason.ineligible_label, 0.8)


def test_the_score_survives_the_regex_evidence_rebuild() -> None:
    observation = _observation("o1", "ABC", "token", 0, 3)
    kept = AdmissionResult(
        observation_ref=observation.ref,
        route=AdmissionRoute.llm_validation,
        status=AdmissionStatus.accepted,
        effective_label="token",
        reason=AdmissionReason.validator_keep,
        score=0.6,
    )

    (result,) = _apply_regex_label_eligibility(
        results=(kept,),
        observations_by_ref={observation.ref: observation},
        constrained_labels=("token",),
        evidence_candidates=(),
        source_text_ref=_source_ref(),
    )

    assert (result.reason, result.score) == (AdmissionReason.missing_regex_evidence, 0.6)


@pytest.mark.parametrize("score", [-0.1, 1.1, float("nan"), float("inf")])
def test_admission_result_score_is_bounded(score: float) -> None:
    with pytest.raises(ValidationError):
        AdmissionResult(
            observation_ref=ObservationRef(detection_result_id="r1", observation_id="o1"),
            route=AdmissionRoute.llm_validation,
            status=AdmissionStatus.accepted,
            effective_label="first_name",
            reason=AdmissionReason.validator_keep,
            score=score,
        )


def test_inventory_reference_to_another_detection_result_is_rejected() -> None:
    text = "Alice"
    observations = (_observation("o1", "Alice", "first_name", 0, 5),)
    inventory = _inventory(text, observations)
    entry = inventory.entries[0].model_copy(
        update={"observation_ref": ObservationRef(detection_result_id="r2", observation_id="o1")}
    )
    inventory = inventory.model_copy(update={"entries": (entry,)})
    decisions = ValidationRequestDecisionSets(
        responses=(ValidationRequestDecisionSet(request_id=inventory.request_id, decisions=()),)
    )

    with pytest.raises(ValueError, match="unknown observation"):
        apply_validation_admission(
            effective_label_policy=EffectiveLabelPolicy(),
            detection_result=_detection_result(text, observations),
            inventories=(inventory,),
            decision_sets=decisions,
        )


def _decision(
    choice: ValidationChoice | None, label: str = "", score: float | None = None
) -> RawValidationDecisionSchema:
    return RawValidationDecisionSchema(id="c1", decision=choice, proposed_label=label, score=score)


_KEEP = ValidationChoice.keep
_DROP = ValidationChoice.drop
_RECLASS = ValidationChoice.reclass


@pytest.mark.parametrize(
    ("answers", "status", "reason", "effective_label", "score"),
    [
        pytest.param(
            (_decision(_KEEP, score=0.8), _decision(_KEEP, score=0.3)),
            AdmissionStatus.accepted,
            AdmissionReason.validator_keep,
            "first_name",
            0.8,
            id="keep-keep-agree",
        ),
        pytest.param(
            (_decision(_DROP), _decision(_DROP)),
            AdmissionStatus.rejected,
            AdmissionReason.validator_drop,
            None,
            None,
            id="drop-drop-agree",
        ),
        pytest.param(
            (_decision(_RECLASS, "city"), _decision(_RECLASS, " CITY ")),
            AdmissionStatus.accepted,
            AdmissionReason.validator_reclass,
            "city",
            None,
            id="reclass-same-label-after-normalisation",
        ),
        pytest.param(
            (_decision(_KEEP, score=0.9), _decision(_DROP, score=0.9)),
            AdmissionStatus.fallback_protected,
            AdmissionReason.conflicting_decisions_fallback,
            "first_name",
            None,
            id="keep-drop-disagree",
        ),
        pytest.param(
            (_decision(_RECLASS, "city"), _decision(_RECLASS, "country")),
            AdmissionStatus.fallback_protected,
            AdmissionReason.conflicting_decisions_fallback,
            "first_name",
            None,
            id="reclass-different-labels",
        ),
        pytest.param(
            (_decision(_KEEP), _decision(_RECLASS, "city")),
            AdmissionStatus.fallback_protected,
            AdmissionReason.conflicting_decisions_fallback,
            "first_name",
            None,
            id="keep-reclass",
        ),
        pytest.param(
            (_decision(None), _decision(_KEEP)),
            AdmissionStatus.fallback_protected,
            AdmissionReason.conflicting_decisions_fallback,
            "first_name",
            None,
            id="none-keep",
        ),
        pytest.param(
            (_decision(_KEEP), _decision(_KEEP), _decision(_DROP)),
            AdmissionStatus.fallback_protected,
            AdmissionReason.conflicting_decisions_fallback,
            "first_name",
            None,
            id="three-answers-not-all-equal",
        ),
    ],
)
def test_repeated_assigned_alias_is_resolved_at_admission(
    answers: tuple[RawValidationDecisionSchema, ...],
    status: AdmissionStatus,
    reason: AdmissionReason,
    effective_label: str | None,
    score: float | None,
) -> None:
    text = "Alice"
    observations = (_observation("o1", "Alice", "first_name", 0, 5),)
    inventory = _inventory(text, observations)
    decisions = ValidationRequestDecisionSets(
        responses=(ValidationRequestDecisionSet(request_id=inventory.request_id, decisions=answers),)
    )

    (result,) = apply_validation_admission(
        effective_label_policy=EffectiveLabelPolicy(),
        detection_result=_detection_result(text, observations),
        inventories=(inventory,),
        decision_sets=decisions,
    )

    assert (result.status, result.reason, result.effective_label, result.score) == (
        status,
        reason,
        effective_label,
        score,
    )


def test_conflicting_repeat_fallback_still_obeys_label_eligibility() -> None:
    text = "Alice"
    observations = (_observation("o1", "Alice", "first_name", 0, 5),)
    policy = EffectiveLabelPolicy.from_labels(allowed_labels=None, excluded_labels=["first_name"])
    inventory = _inventory(text, observations).model_copy(update={"effective_label_policy": policy})
    decisions = ValidationRequestDecisionSets(
        responses=(
            ValidationRequestDecisionSet(
                request_id=inventory.request_id,
                decisions=(_decision(_KEEP), _decision(_DROP)),
            ),
        )
    )

    (result,) = apply_validation_admission(
        effective_label_policy=policy,
        detection_result=_detection_result(text, observations),
        inventories=(inventory,),
        decision_sets=decisions,
    )

    assert (result.status, result.reason) == (AdmissionStatus.rejected, AdmissionReason.ineligible_label)


def test_conflicting_repeat_logs_counts_only(caplog: pytest.LogCaptureFixture) -> None:
    text = "Alice Bob"
    observations = (
        _observation("o1", "Alice", "first_name", 0, 5),
        _observation("o2", "Bob", "first_name", 6, 9),
    )
    inventory = _inventory(text, observations)
    decisions = ValidationRequestDecisionSets(
        responses=(
            ValidationRequestDecisionSet(
                request_id=inventory.request_id,
                decisions=(
                    _decision(_KEEP),
                    _decision(_DROP),
                    RawValidationDecisionSchema(id="c2", decision=_KEEP),
                    RawValidationDecisionSchema(id="c2", decision=_KEEP),
                ),
            ),
        )
    )

    with caplog.at_level(logging.WARNING, logger="anonymizer.detection.admission"):
        apply_validation_admission(
            effective_label_policy=EffectiveLabelPolicy(),
            detection_result=_detection_result(text, observations),
            inventories=(inventory,),
            decision_sets=decisions,
        )

    messages = [record.getMessage() for record in dict.fromkeys(caplog.records)]
    assert messages == [
        "validation response validation-request-1: 2 aliases answered more than once; "
        "1 agreed, 1 disagreed and kept as fallback"
    ]
    assert not any("Alice" in message or "Bob" in message or "c1" in message for message in messages)


def test_direct_acceptance_does_not_require_a_validation_request() -> None:
    text = "TOKEN-123"
    observation = _observation(
        "o1",
        text,
        "api_key",
        0,
        len(text),
        route=AdmissionRoute.direct_acceptance,
    )

    results = apply_validation_admission(
        effective_label_policy=EffectiveLabelPolicy(),
        detection_result=_detection_result(text, (observation,)),
        inventories=(),
        decision_sets=ValidationRequestDecisionSets(),
    )

    assert results[0].status is AdmissionStatus.accepted
    assert results[0].reason is AdmissionReason.direct_acceptance


def test_unknown_aliases_are_ignored_and_logged_without_their_contents(caplog: pytest.LogCaptureFixture) -> None:
    text = "Alice"
    observations = (_observation("o1", text, "first_name", 0, len(text)),)
    inventory = _inventory(text, observations)
    unknown_alias = "sensitive-model-output"
    decisions = ValidationRequestDecisionSets(
        responses=(
            ValidationRequestDecisionSet(
                request_id=inventory.request_id,
                decisions=(
                    RawValidationDecisionSchema(id="c1", decision=ValidationChoice.keep),
                    RawValidationDecisionSchema(id=unknown_alias, decision=ValidationChoice.drop),
                    RawValidationDecisionSchema(id=unknown_alias, decision=ValidationChoice.drop),
                ),
            ),
        )
    )

    with caplog.at_level(logging.WARNING, logger="anonymizer.detection.admission"):
        results = apply_validation_admission(
            effective_label_policy=EffectiveLabelPolicy(),
            detection_result=_detection_result(text, observations),
            inventories=(inventory,),
            decision_sets=decisions,
        )

    assert len(results) == 1
    assert results[0].status is AdmissionStatus.accepted
    assert "ignored 2 entries with unknown aliases" in caplog.text
    assert inventory.request_id in caplog.text
    assert unknown_alias not in caplog.text
    assert text not in caplog.text
    assert len(decisions.responses[0].decisions) == 3


def test_admission_results_reject_equivalent_observation_refs() -> None:
    observation = _observation("o1", "Alice", "first_name", 0, 5, route=AdmissionRoute.direct_acceptance)
    result = apply_validation_admission(
        effective_label_policy=EffectiveLabelPolicy(),
        detection_result=_detection_result("Alice", (observation,)),
        inventories=(),
        decision_sets=ValidationRequestDecisionSets(),
    )[0]

    with pytest.raises(ValueError, match="each observation at most once"):
        AdmissionResults(results=(result, result.model_copy(deep=True)))


def test_label_eligibility_is_applied_to_terminal_admission() -> None:
    text = "Alice Seattle"
    observations = (
        _observation("o1", "Alice", "first_name", 0, 5),
        _observation("o2", "Seattle", "country", 6, 13),
    )
    inventory = _inventory(text, observations).model_copy(
        update={
            "effective_label_policy": EffectiveLabelPolicy(
                allowed_labels=("first_name", "city"),
                excluded_labels=("country",),
            )
        }
    )
    decisions = ValidationRequestDecisionSets(
        responses=(
            ValidationRequestDecisionSet(
                request_id=inventory.request_id,
                decisions=(
                    RawValidationDecisionSchema(id="c1", decision=ValidationChoice.keep),
                    RawValidationDecisionSchema(
                        id="c2",
                        decision=ValidationChoice.reclass,
                        proposed_label=" COUNTRY ",
                    ),
                ),
            ),
        )
    )

    results = apply_validation_admission(
        effective_label_policy=inventory.effective_label_policy,
        detection_result=_detection_result(text, observations),
        inventories=(inventory,),
        decision_sets=decisions,
    )

    assert results[0].effective_label == "first_name"
    assert results[1].status is AdmissionStatus.rejected
    assert results[1].reason is AdmissionReason.ineligible_label


def test_reserved_prompt_label_is_ineligible_model_output() -> None:
    text = "Alice"
    observations = (_observation("o1", "Alice", "first_name", 0, 5),)
    inventory = _inventory(text, observations)

    results = apply_validation_admission(
        effective_label_policy=EffectiveLabelPolicy(),
        detection_result=_detection_result(text, observations),
        inventories=(inventory,),
        decision_sets=ValidationRequestDecisionSets(
            responses=(
                ValidationRequestDecisionSet(
                    request_id=inventory.request_id,
                    decisions=(
                        RawValidationDecisionSchema(
                            id="c1",
                            decision=ValidationChoice.reclass,
                            proposed_label="NAGROUP_g1",
                        ),
                    ),
                ),
            )
        ),
    )

    assert results[0].status is AdmissionStatus.rejected
    assert results[0].reason is AdmissionReason.ineligible_label


def test_admission_requires_an_explicit_label_policy() -> None:
    assert (
        inspect.signature(apply_validation_admission).parameters["effective_label_policy"].default
        is inspect.Parameter.empty
    )


@pytest.mark.parametrize(
    ("allowed", "excluded", "expected"),
    [
        (None, [], AdmissionStatus.accepted),
        ([], [], AdmissionStatus.rejected),
        (["FIRST_NAME"], [], AdmissionStatus.accepted),
        (["email"], [], AdmissionStatus.rejected),
        (None, [" FIRST_NAME "], AdmissionStatus.rejected),
    ],
)
def test_direct_acceptance_without_inventories_uses_configured_policy(
    allowed: list[str] | None, excluded: list[str], expected: AdmissionStatus
) -> None:
    observation = _observation("o1", "Alice", "first_name", 0, 5, route=AdmissionRoute.direct_acceptance)
    results = apply_validation_admission(
        detection_result=_detection_result("Alice", (observation,)),
        inventories=(),
        decision_sets=ValidationRequestDecisionSets(),
        effective_label_policy=EffectiveLabelPolicy.from_labels(allowed_labels=allowed, excluded_labels=excluded),
    )

    assert results[0].status is expected
    if expected is AdmissionStatus.rejected:
        assert results[0].reason is AdmissionReason.ineligible_label


@pytest.mark.parametrize("mismatched_request_index", [0, 1])
def test_inventory_policy_must_match_configured_policy(mismatched_request_index: int) -> None:
    observations = (_observation("o1", "Alice", "first_name", 0, 5),)
    inventory = _inventory("Alice", observations)
    inventories = [inventory, inventory.model_copy(update={"request_id": "validation-request-2"})]
    inventories[mismatched_request_index] = inventories[mismatched_request_index].model_copy(
        update={"effective_label_policy": EffectiveLabelPolicy(excluded_labels=("first_name",))}
    )

    with pytest.raises(ValueError, match="inventories do not match the effective label policy"):
        apply_validation_admission(
            detection_result=_detection_result("Alice", observations),
            inventories=tuple(inventories),
            decision_sets=ValidationRequestDecisionSets(),
            effective_label_policy=EffectiveLabelPolicy(),
        )
