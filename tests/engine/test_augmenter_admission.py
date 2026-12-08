# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Augmenter observations go through the one validation pass: seed twins, and the protect rule."""

from __future__ import annotations

import pytest

from anonymizer.engine.constants import SOURCE_KIND_AUGMENTER
from anonymizer.engine.detection.admission import apply_validation_admission, seed_twins
from anonymizer.engine.detection.chunked_validation import build_validation_conflict_groups
from anonymizer.engine.schemas import (
    AdmissionReason,
    AdmissionResult,
    AdmissionRoute,
    AdmissionStatus,
    DetectionResult,
    DetectionResultBatch,
    EffectiveLabelPolicy,
    LocateTier,
    Observation,
    RawValidationDecisionSchema,
    SourceTextRef,
    SourceView,
    ValidationChoice,
    ValidationInventoryEntry,
    ValidationRequestDecisionSet,
    ValidationRequestDecisionSets,
    ValidationRequestInventory,
)

_TEXT = "Ask May now"
_REF = SourceTextRef(record_id="record-1", field_id="text")
_VIEW = SourceView(source_text_ref=_REF, start_position=0, end_position=len(_TEXT))
_CONFIGURED = ["first_name", "last_name", "date"]


def _observation(result_id: str, kind: str, label: str = "first_name", tier: LocateTier | None = None) -> Observation:
    return Observation(
        detection_result_id=result_id,
        observation_id="o1",
        source_text_ref=_REF,
        value="May",
        label=label,
        start_position=4,
        end_position=7,
        source_kind=kind,
        source_instance=kind,
        admission_route=AdmissionRoute.llm_validation,
        locate_tier=tier,
    )


def _result(*observations: Observation) -> DetectionResult:
    first = observations[0]
    return DetectionResult(
        detection_result_id=first.detection_result_id,
        source_view=_VIEW,
        source_kind=first.source_kind,
        source_instance=first.source_instance,
        observations=observations,
    )


def _augmenter(label: str = "first_name", tier: LocateTier = LocateTier.exact) -> Observation:
    return _observation("augmentation", SOURCE_KIND_AUGMENTER, label, tier)


def _seed(label: str = "first_name") -> Observation:
    return _observation("seed", "initial_detector", label)


def _decision(choice: ValidationChoice | None, proposed: str = "") -> RawValidationDecisionSchema:
    return RawValidationDecisionSchema(id="c1", decision=choice, proposed_label=proposed)


def _admit(
    batch: DetectionResultBatch,
    sent: Observation,
    decision: RawValidationDecisionSchema,
    *,
    protected: list[str] | None = _CONFIGURED,
    allowed: list[str] | None = None,
    excluded: list[str] | None = None,
    constrained: tuple[str, ...] = (),
) -> dict[str, AdmissionResult]:
    policy = EffectiveLabelPolicy.from_labels(allowed_labels=allowed, excluded_labels=excluded or [])
    inventory = ValidationRequestInventory(
        request_id="validation-request-1",
        source_text_ref=_REF,
        context_view=_VIEW,
        source_context=_TEXT,
        effective_label_policy=policy,
        entries=(
            ValidationInventoryEntry(
                alias="c1",
                observation_ref=sent.ref,
                value=sent.value,
                label=sent.label,
                start_position=sent.start_position,
                end_position=sent.end_position,
            ),
        ),
    )
    results = apply_validation_admission(
        detection_result=batch,
        inventories=(inventory,),
        decision_sets=ValidationRequestDecisionSets(
            responses=(ValidationRequestDecisionSet(request_id=inventory.request_id, decisions=(decision,)),)
        ),
        effective_label_policy=policy,
        regex_constrained_entity_labels=list(constrained),
        protected_labels=protected,
    )
    return {result.observation_ref.detection_result_id: result for result in results}


def test_a_seed_twin_is_not_sent_and_the_seed_decision_rules_it() -> None:
    seed, twin, other = _seed(), _augmenter(), _augmenter(label="last_name")
    batch = DetectionResultBatch(
        results=(_result(seed), _result(twin, other.model_copy(update={"observation_id": "o2"})))
    )
    assert seed_twins(batch.observations) == {twin.ref: seed.ref}
    [group] = build_validation_conflict_groups(batch.observations)
    assert twin.ref not in {o.ref for o in group}
    assert len(group) == 2  # the seed and the augmenter's other label

    admitted = _admit(
        DetectionResultBatch(results=(_result(seed), _result(twin))), seed, _decision(ValidationChoice.keep)
    )
    assert admitted["augmentation"].reason is AdmissionReason.validator_keep


def test_a_protected_tier_1_value_survives_a_drop_and_its_seed_twin_too() -> None:
    seed, twin = _seed(), _augmenter()
    admitted = _admit(
        DetectionResultBatch(results=(_result(seed), _result(twin))), seed, _decision(ValidationChoice.drop)
    )
    assert admitted["seed"].status is AdmissionStatus.rejected
    assert (admitted["augmentation"].status, admitted["augmentation"].reason) == (
        AdmissionStatus.accepted,
        AdmissionReason.augmenter_protected,
    )


@pytest.mark.parametrize("protected", [_CONFIGURED, None], ids=["protect", "validate"])
@pytest.mark.parametrize("twin", [False, True], ids=["sent", "seed-twin"])
def test_validate_lets_a_drop_reject_every_augmenter_value(protected: list[str] | None, twin: bool) -> None:
    observation = _augmenter()
    results = (_result(_seed()), _result(observation)) if twin else (_result(observation),)
    admitted = _admit(
        DetectionResultBatch(results=results),
        _seed() if twin else observation,
        _decision(ValidationChoice.drop),
        protected=protected,
    )
    expected = AdmissionReason.augmenter_protected if protected else AdmissionReason.validator_drop
    assert admitted["augmentation"].reason is expected


@pytest.mark.parametrize("protected", [_CONFIGURED, None], ids=["protect", "validate"])
@pytest.mark.parametrize(
    "observation",
    [
        pytest.param(_augmenter(tier=LocateTier.word), id="tier-2"),
        pytest.param(_augmenter(tier=LocateTier.narrow), id="tier-3"),
        pytest.param(_augmenter(label="nickname"), id="invented-label"),
    ],
)
def test_a_drop_rejects_what_protect_does_not_cover(observation: Observation, protected: list[str] | None) -> None:
    admitted = _admit(
        DetectionResultBatch(results=(_result(observation),)),
        observation,
        _decision(ValidationChoice.drop),
        protected=protected,
    )
    assert admitted["augmentation"].reason is AdmissionReason.validator_drop


@pytest.mark.parametrize("protected", [_CONFIGURED, None], ids=["protect", "validate"])
def test_a_reclass_applies_under_both_settings(protected: list[str] | None) -> None:
    observation = _augmenter()
    admitted = _admit(
        DetectionResultBatch(results=(_result(observation),)),
        observation,
        _decision(ValidationChoice.reclass, "date"),
        protected=protected,
    )
    assert (admitted["augmentation"].effective_label, admitted["augmentation"].reason) == (
        "date",
        AdmissionReason.validator_reclass,
    )


@pytest.mark.parametrize(
    ("proposed", "scope"),
    [
        pytest.param("nagroup_g1", {}, id="reserved"),
        pytest.param("date", {"allowed": ["first_name"]}, id="unlisted"),
        pytest.param("date", {"excluded": ["date"]}, id="excluded"),
        pytest.param("date", {"constrained": ("date",)}, id="regex-only"),
    ],
)
def test_a_protected_reclass_to_an_ineligible_label_keeps_the_proposed_label(proposed: str, scope: dict) -> None:
    observation = _augmenter()
    admitted = _admit(
        DetectionResultBatch(results=(_result(observation),)),
        observation,
        _decision(ValidationChoice.reclass, proposed),
        **scope,
    )
    assert (
        admitted["augmentation"].status,
        admitted["augmentation"].effective_label,
        admitted["augmentation"].reason,
    ) == (AdmissionStatus.fallback_protected, "first_name", AdmissionReason.ineligible_reclass_fallback)


@pytest.mark.parametrize("protected", [_CONFIGURED, None], ids=["protect", "validate"])
def test_an_ineligible_proposed_label_is_rejected_under_every_setting(protected: list[str] | None) -> None:
    observation = _augmenter()
    admitted = _admit(
        DetectionResultBatch(results=(_result(observation),)),
        observation,
        _decision(ValidationChoice.keep),
        excluded=["first_name"],
        protected=protected,
    )
    assert admitted["augmentation"].reason is AdmissionReason.ineligible_label


_DECISIONS = [
    pytest.param(_decision(ValidationChoice.keep), id="keep"),
    pytest.param(_decision(ValidationChoice.drop), id="drop"),
    pytest.param(_decision(ValidationChoice.reclass, "date"), id="reclass-eligible"),
    pytest.param(_decision(ValidationChoice.reclass, "nagroup_g2"), id="reclass-reserved"),
    pytest.param(_decision(ValidationChoice.reclass, "ssn"), id="reclass-unlisted"),
    pytest.param(_decision(ValidationChoice.reclass, "token"), id="reclass-regex-only"),
    pytest.param(_decision(ValidationChoice.reclass, ""), id="reclass-blank"),
    pytest.param(_decision(None), id="missing"),
]


@pytest.mark.parametrize("decision", _DECISIONS)
@pytest.mark.parametrize("twin", [False, True], ids=["sent", "seed-twin"])
def test_protected_scope_and_an_eligible_proposed_label_are_never_rejected(
    decision: RawValidationDecisionSchema, twin: bool
) -> None:
    """The invariant over every validator output: a tier-1 augmenter observation with a configured, eligible label
    is kept, whatever the validator says about it or about its seed twin."""
    observation = _augmenter()
    results = (_result(_seed()), _result(observation)) if twin else (_result(observation),)
    sent = _seed() if twin else observation
    admitted = _admit(
        DetectionResultBatch(results=results), sent, decision, allowed=_CONFIGURED, constrained=("token",)
    )
    assert admitted["augmentation"].status is not AdmissionStatus.rejected
