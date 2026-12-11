# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``augmenter_values="protect"`` covers at least every character ``"validate"`` covers."""

from __future__ import annotations

import random
import re

import pytest

from anonymizer.engine.constants import SOURCE_KIND_AUGMENTER
from anonymizer.engine.detection.admission import apply_validation_admission, seed_twins
from anonymizer.engine.detection.candidates import (
    coalesce_exact_candidates,
    materialize_admitted_candidates,
    reconcile_candidates,
)
from anonymizer.engine.schemas import (
    AdmissionReason,
    AdmissionResults,
    AdmissionRoute,
    DetectionResult,
    DetectionResultBatch,
    EffectiveLabelPolicy,
    LocateTier,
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

_REF = SourceTextRef(record_id="r", field_id="text")
_LABELS = ["first_name", "last_name", "city"]
_WORDS = ["Ann", "Lee", "Mary", "Jo", "Smith", "at", "the", "Oslo", "Bo"]


def _obs(
    result_id: str,
    observation_id: str,
    kind: str,
    text: str,
    start: int,
    end: int,
    label: str,
    tier: LocateTier | None = None,
    route: AdmissionRoute = AdmissionRoute.llm_validation,
    context_verified: bool | None = None,
) -> Observation:
    return Observation(
        detection_result_id=result_id,
        observation_id=observation_id,
        source_text_ref=_REF,
        value=text[start:end],
        label=label,
        start_position=start,
        end_position=end,
        source_kind=kind,
        source_instance=kind,
        admission_route=route,
        locate_tier=tier,
        context_verified=context_verified,
    )


def _covered(
    text: str,
    observations: list[Observation],
    decisions: dict[ObservationRef, ValidationChoice],
    *,
    protect: bool,
    allowed_labels: list[str] | None = None,
    proposed_labels: dict[ObservationRef, str] | None = None,
) -> tuple[set[int], dict[ObservationRef, AdmissionReason]]:
    """The characters the final candidates cover, and each observation's admission reason."""
    view = SourceView(source_text_ref=_REF, start_position=0, end_position=len(text))
    by_result: dict[str, list[Observation]] = {}
    for observation in observations:
        by_result.setdefault(observation.detection_result_id, []).append(observation)
    batch = DetectionResultBatch(
        results=tuple(
            DetectionResult(
                detection_result_id=result_id,
                source_view=view,
                source_kind=group[0].source_kind,
                source_instance=group[0].source_instance,
                observations=tuple(group),
            )
            for result_id, group in by_result.items()
        )
    )
    twins = seed_twins(batch.observations)
    sent = [o for o in batch.observations if o.admission_route is AdmissionRoute.llm_validation and o.ref not in twins]
    policy = EffectiveLabelPolicy.from_labels(allowed_labels=allowed_labels, excluded_labels=[])
    entries = tuple(
        ValidationInventoryEntry(
            alias=f"c{i + 1}",
            observation_ref=o.ref,
            value=o.value,
            label=o.label,
            start_position=o.start_position,
            end_position=o.end_position,
        )
        for i, o in enumerate(sent)
    )
    inventories = (
        (
            ValidationRequestInventory(
                request_id="q",
                source_text_ref=_REF,
                context_view=view,
                source_context=text,
                effective_label_policy=policy,
                entries=entries,
            ),
        )
        if entries
        else ()
    )
    decision_sets = ValidationRequestDecisionSets(
        responses=(
            ValidationRequestDecisionSet(
                request_id="q",
                decisions=tuple(
                    RawValidationDecisionSchema(
                        id=e.alias,
                        decision=decisions[o.ref],
                        proposed_label=(proposed_labels or {}).get(o.ref, ""),
                    )
                    for e, o in zip(entries, sent)
                ),
            ),
        )
        if entries
        else ()
    )
    admissions = apply_validation_admission(
        detection_result=batch,
        inventories=inventories,
        decision_sets=decision_sets,
        effective_label_policy=policy,
        protected_labels=_LABELS if protect else None,
    )
    final = reconcile_candidates(
        coalesce_exact_candidates(
            materialize_admitted_candidates(
                canonical_text=text, detection_result=batch, admission_results=AdmissionResults(results=admissions)
            )
        )
    )
    covered = {i for c in final for i in range(c.start_position, c.end_position)}
    return covered, {result.observation_ref: result.reason for result in admissions}


def _random_case(
    rng: random.Random, *, word_aligned: bool
) -> tuple[str, list[Observation], dict[ObservationRef, ValidationChoice]]:
    tokens = [rng.choice(_WORDS) for _ in range(rng.randint(2, 7))]
    text = " ".join(tokens)
    bounds, position = [], 0
    for token in tokens:
        bounds.append((position, position + len(token)))
        position += len(token) + 1
    observations: list[Observation] = []
    for i in range(rng.randint(0, 4)):
        if word_aligned:
            a = rng.randrange(len(bounds))
            b = rng.randrange(a, min(len(bounds), a + 3))
            start, end = bounds[a][0], bounds[b][1]
        else:
            start = rng.randrange(len(text))
            end = rng.randint(start + 1, min(len(text), start + 10))
        if not text[start:end].strip():
            continue
        kind = rng.choice(["initial_detector", "initial_detector", "regex_builtin"])
        route = (
            AdmissionRoute.direct_acceptance
            if kind == "regex_builtin" and rng.random() < 0.5
            else AdmissionRoute.llm_validation
        )
        observations.append(_obs(kind, f"o{i}", kind, text, start, end, rng.choice(_LABELS), route=route))
    for i in range(rng.randint(0, 3)):
        a = rng.randrange(len(bounds))
        b = rng.randrange(a, min(len(bounds), a + 3))
        value = text[bounds[a][0] : bounds[b][1]]
        occurrences = [m.start() for m in re.finditer(r"(?<!\w)" + re.escape(value) + r"(?!\w)", text)]
        tier = rng.choice([LocateTier.exact, LocateTier.exact, None])
        for j, start in enumerate(occurrences):
            observations.append(
                _obs(
                    "aug",
                    f"a{i}_{j}",
                    SOURCE_KIND_AUGMENTER,
                    text,
                    start,
                    start + len(value),
                    rng.choice(_LABELS),
                    tier or rng.choice([t for t in LocateTier if t is not LocateTier.exact]),
                    context_verified=True if tier else None,
                )
            )
    seen: set[ObservationRef] = set()
    unique: list[Observation] = []
    for observation in observations:
        if observation.ref not in seen:
            seen.add(observation.ref)
            unique.append(observation)
    decisions = {o.ref: rng.choice([ValidationChoice.keep, ValidationChoice.drop]) for o in unique}
    return text, unique, decisions


def test_protected_augmenter_value_does_not_release_a_validator_kept_name() -> None:
    text = "Mary Ann Lee Jo"
    first = _obs("det", "o1", "initial_detector", text, 0, 8, "first_name")
    last = _obs("det", "o2", "initial_detector", text, 9, 12, "last_name")
    augmented = _obs(
        "aug", "o1", SOURCE_KIND_AUGMENTER, text, 5, 15, "last_name", LocateTier.exact, context_verified=True
    )
    decisions = {
        first.ref: ValidationChoice.keep,
        last.ref: ValidationChoice.keep,
        augmented.ref: ValidationChoice.drop,
    }

    validated, validated_reasons = _covered(text, [first, last, augmented], decisions, protect=False)
    protected, protected_reasons = _covered(text, [first, last, augmented], decisions, protect=True)

    assert validated_reasons[augmented.ref] is AdmissionReason.validator_drop
    assert protected_reasons[augmented.ref] is AdmissionReason.augmenter_protected
    assert set(range(4)) <= protected  # "Mary"
    assert validated <= protected


def test_protected_value_reclassed_out_of_scope_does_not_release_a_validator_kept_name() -> None:
    text = "Mary Ann Lee Jo"
    first = _obs("det", "o1", "initial_detector", text, 0, 8, "first_name")
    last = _obs("det", "o2", "initial_detector", text, 9, 12, "last_name")
    augmented = _obs(
        "aug", "o1", SOURCE_KIND_AUGMENTER, text, 5, 15, "last_name", LocateTier.exact, context_verified=True
    )
    decisions = {
        first.ref: ValidationChoice.keep,
        last.ref: ValidationChoice.keep,
        augmented.ref: ValidationChoice.reclass,
    }
    kwargs = {"allowed_labels": _LABELS, "proposed_labels": {augmented.ref: "organization_name"}}

    validated, validated_reasons = _covered(text, [first, last, augmented], decisions, protect=False, **kwargs)
    protected, protected_reasons = _covered(text, [first, last, augmented], decisions, protect=True, **kwargs)

    assert validated_reasons[augmented.ref] is AdmissionReason.ineligible_label
    assert protected_reasons[augmented.ref] is AdmissionReason.ineligible_reclass_fallback
    assert set(range(4)) <= protected  # "Mary"
    assert validated <= protected


@pytest.mark.parametrize("word_aligned", [True, False])
def test_protect_covers_at_least_what_validate_covers(word_aligned: bool) -> None:
    rng = random.Random(1234 + word_aligned)
    failures = []
    protect_only = 0
    for _ in range(600):
        text, observations, decisions = _random_case(rng, word_aligned=word_aligned)
        if not observations:
            continue
        validated, _ = _covered(text, observations, decisions, protect=False)
        protected, reasons = _covered(text, observations, decisions, protect=True)
        protect_only += sum(reason is AdmissionReason.augmenter_protected for reason in reasons.values())
        lost = validated - protected
        if lost:
            failures.append((text, sorted(lost)))
    assert not failures, failures[:3]
    assert protect_only > 0  # protect engaged: some dropped augmenter values were kept only under protect
