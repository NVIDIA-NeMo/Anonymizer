# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Sequence
from typing import TypeVar

from anonymizer.config.entity_labels import in_label_scope, is_reserved_entity_label, label_keys, normalize_entity_label
from anonymizer.engine.constants import REGEX_SOURCE_KINDS, SOURCE_KIND_AUGMENTER
from anonymizer.engine.schemas import (
    AdmissionReason,
    AdmissionResult,
    AdmissionRoute,
    AdmissionStatus,
    AdmittedCandidate,
    DetectionResult,
    DetectionResultBatch,
    EffectiveLabelPolicy,
    LocateTier,
    Observation,
    ObservationRef,
    RawValidationDecisionSchema,
    SourceTextRef,
    ValidationChoice,
    ValidationInventoryEntry,
    ValidationRequestDecisionSets,
    ValidationRequestInventory,
)
from anonymizer.engine.spans import Span

_T = TypeVar("_T")
logger = logging.getLogger("anonymizer.detection.admission")


def apply_validation_admission(
    *,
    detection_result: DetectionResult | DetectionResultBatch,
    inventories: tuple[ValidationRequestInventory, ...],
    decision_sets: ValidationRequestDecisionSets,
    effective_label_policy: EffectiveLabelPolicy,
    regex_constrained_entity_labels: Sequence[str] = (),
    regex_evidence_candidates: Sequence[AdmittedCandidate] = (),
    protected_labels: Collection[str] | None = None,
) -> tuple[AdmissionResult, ...]:
    """Consume request-scoped validation decisions into terminal outcomes once.

    An augmenter observation that is the seed twin of a detector observation (``seed_twins``) is not sent; the
    seed's decision rules it. ``protected_labels`` (label keys; None protects nothing) are the labels whose tier-1
    augmenter observations a validator drop does not release (``_protected``)."""
    if any(inventory.effective_label_policy != effective_label_policy for inventory in inventories):
        raise ValueError("validation request inventories do not match the effective label policy")
    observations_by_ref = {observation.ref: observation for observation in detection_result.observations}
    inventories_by_id = _index_unique(
        inventories,
        key_name="validation inventory request ID",
        key=lambda item: item.request_id,
    )
    responses_by_id = _index_unique(
        decision_sets.responses,
        key_name="validation response request ID",
        key=lambda item: item.request_id,
    )
    if set(responses_by_id) != set(inventories_by_id):
        raise ValueError("validation responses must match dispatched request inventories exactly")

    admissions_by_observation: dict[ObservationRef, AdmissionResult] = {}
    decisions_by_observation: dict[ObservationRef, RawValidationDecisionSchema | None] = {}
    twins = seed_twins(detection_result.observations)
    protected_keys = None if protected_labels is None else label_keys(protected_labels)

    def protected(observation: Observation) -> bool:
        return _protected(observation, protected_keys)

    for request_id, inventory in inventories_by_id.items():
        response = responses_by_id[request_id]
        assigned_aliases = {entry.alias for entry in inventory.entries}
        decisions_by_alias, agreed_count, conflicting_aliases = _resolve_repeated_aliases(
            response.decisions, assigned_aliases
        )
        if agreed_count or conflicting_aliases:
            logger.warning(
                "validation response %s: %d aliases answered more than once; "
                "%d agreed, %d disagreed and kept as fallback",
                request_id,
                agreed_count + len(conflicting_aliases),
                agreed_count,
                len(conflicting_aliases),
            )
        unknown_alias_count = sum(decision.id not in assigned_aliases for decision in response.decisions)
        if unknown_alias_count:
            logger.warning(
                "validation response %s: ignored %d entries with unknown aliases",
                request_id,
                unknown_alias_count,
            )
        for entry in inventory.entries:
            observation = observations_by_ref.get(entry.observation_ref)
            if observation is None:
                raise ValueError("validation inventory references an unknown observation")
            if entry.observation_ref in admissions_by_observation:
                raise ValueError("an observation was assigned to more than one validation request")
            _validate_inventory_entry(observation, entry)
            decision = decisions_by_alias.get(entry.alias)
            decisions_by_observation[entry.observation_ref] = decision
            admissions_by_observation[entry.observation_ref] = _admit_llm_observation(
                observation=observation,
                decision=decision,
                protected=protected(observation),
                conflicting=entry.alias in conflicting_aliases,
            )
    for twin_ref, seed_ref in twins.items():
        twin = observations_by_ref[twin_ref]
        if observations_by_ref[seed_ref].admission_route is AdmissionRoute.direct_acceptance:
            admissions_by_observation[twin_ref] = AdmissionResult(
                observation_ref=twin_ref,
                route=twin.admission_route,
                status=AdmissionStatus.accepted,
                effective_label=twin.label,
                reason=AdmissionReason.seed_direct_acceptance,
            )
            continue
        if seed_ref not in decisions_by_observation:
            raise ValueError("a seed twin's seed observation was not assigned to a validation request")
        admissions_by_observation[twin_ref] = _admit_llm_observation(
            observation=twin,
            decision=decisions_by_observation[seed_ref],
            protected=protected(twin),
            conflicting=admissions_by_observation[seed_ref].reason is AdmissionReason.conflicting_decisions_fallback,
        )

    def admitted(observation: Observation) -> AdmissionResult:
        if observation.admission_route is AdmissionRoute.direct_acceptance:
            return AdmissionResult(
                observation_ref=observation.ref,
                route=observation.admission_route,
                status=AdmissionStatus.accepted,
                effective_label=observation.label,
                reason=AdmissionReason.direct_acceptance,
            )
        admission = admissions_by_observation.get(observation.ref)
        if admission is None:
            raise ValueError("an LLM-validated observation was not assigned to a validation request")
        return admission

    eligible = tuple(
        _apply_label_eligibility(admitted(observation), effective_label_policy)
        for observation in detection_result.observations
    )
    results = _apply_regex_label_eligibility(
        results=eligible,
        observations_by_ref=observations_by_ref,
        constrained_labels=regex_constrained_entity_labels,
        evidence_candidates=regex_evidence_candidates,
        source_text_ref=detection_result.source_view.source_text_ref,
    )
    constrained = label_keys(regex_constrained_entity_labels)
    return tuple(
        _keep_proposed_label(result, observations_by_ref[result.observation_ref], effective_label_policy, constrained)
        if protected(observations_by_ref[result.observation_ref])
        else result
        for result in results
    )


def seed_twins(observations: Iterable[Observation]) -> dict[ObservationRef, ObservationRef]:
    """Each augmenter observation whose span and label key equal a detector or regex observation's (either route),
    mapped to the first such observation: the twin is not sent to the validator, and the seed's decision rules it (a
    directly accepted seed accepts its twin)."""
    observations = tuple(observations)
    seeds: dict[tuple[Span, str], ObservationRef] = {}
    for observation in observations:
        if observation.source_kind != SOURCE_KIND_AUGMENTER:
            seeds.setdefault((observation.span, normalize_entity_label(observation.label)), observation.ref)
    return {
        observation.ref: seeds[key]
        for observation in observations
        if observation.source_kind == SOURCE_KIND_AUGMENTER
        and (key := (observation.span, normalize_entity_label(observation.label))) in seeds
    }


def _protected(observation: Observation, protected_keys: set[str] | None) -> bool:
    """Whether a validator drop keeps ``observation``: an augmenter observation located at tier 1 (``exact``) whose
    context the reply verified (``context_verified``) and whose label is one of ``protected_keys`` (the configured
    labels, so an invented label is always judged)."""
    return (
        protected_keys is not None
        and observation.source_kind == SOURCE_KIND_AUGMENTER
        and observation.locate_tier is LocateTier.exact
        and observation.context_verified is True
        and normalize_entity_label(observation.label) in protected_keys
    )


def _label_eligible(label: str, policy: EffectiveLabelPolicy, constrained: set[str]) -> bool:
    key = normalize_entity_label(label)
    allowed = None if policy.allowed_labels is None else label_keys(policy.allowed_labels)
    excluded = label_keys(policy.excluded_labels) | constrained
    return bool(key) and not is_reserved_entity_label(key) and in_label_scope(key, excluded=excluded, allowed=allowed)


def _keep_proposed_label(
    result: AdmissionResult, observation: Observation, policy: EffectiveLabelPolicy, constrained: set[str]
) -> AdmissionResult:
    """A protected observation that a reclass to an ineligible label rejected keeps its value with its own (proposed)
    label, as long as that label is eligible itself."""
    if result.status is not AdmissionStatus.rejected or not _label_eligible(observation.label, policy, constrained):
        return result
    return AdmissionResult(
        observation_ref=result.observation_ref,
        route=result.route,
        status=AdmissionStatus.fallback_protected,
        effective_label=normalize_entity_label(observation.label),
        reason=AdmissionReason.ineligible_reclass_fallback,
        score=result.score,
    )


def _effective_label_key(result: AdmissionResult) -> str:
    """The normalized effective label of ``result``; empty when it has none."""
    return normalize_entity_label(result.effective_label or "")


def _apply_regex_label_eligibility(
    *,
    results: tuple[AdmissionResult, ...],
    observations_by_ref: dict[ObservationRef, Observation],
    constrained_labels: Sequence[str],
    evidence_candidates: Sequence[AdmittedCandidate],
    source_text_ref: SourceTextRef,
) -> tuple[AdmissionResult, ...]:
    """Restrict regex-only labels before any overlap can erase alternatives."""
    constrained = {normalize_entity_label(label) for label in constrained_labels}
    if not constrained:
        return results
    evidence: set[tuple[Span, str]] = {
        (observations_by_ref[result.observation_ref].span, _effective_label_key(result))
        for result in results
        if result.status is AdmissionStatus.accepted
        and observations_by_ref[result.observation_ref].source_kind in REGEX_SOURCE_KINDS
        and normalize_entity_label(observations_by_ref[result.observation_ref].label) == _effective_label_key(result)
    }
    evidence.update(
        (candidate.span, normalize_entity_label(candidate.label))
        for candidate in evidence_candidates
        if candidate.source_text_ref == source_text_ref
        and any(origin.source_kind in REGEX_SOURCE_KINDS for origin in candidate.accepted_origins)
    )

    def unsupported(result: AdmissionResult) -> bool:
        """A retained result of a regex-only label with no regex evidence at its span (and not a regex's own
        fallback)."""
        observation = observations_by_ref[result.observation_ref]
        label = _effective_label_key(result)
        original_regex_fallback = (
            result.status is AdmissionStatus.fallback_protected
            and observation.source_kind in REGEX_SOURCE_KINDS
            and label == normalize_entity_label(observation.label)
        )
        return (
            result.status is not AdmissionStatus.rejected
            and label in constrained
            and (observation.span, label) not in evidence
            and not original_regex_fallback
        )

    return tuple(
        AdmissionResult(
            observation_ref=result.observation_ref,
            route=result.route,
            status=AdmissionStatus.rejected,
            reason=AdmissionReason.missing_regex_evidence,
            score=result.score,
        )
        if unsupported(result)
        else result
        for result in results
    )


def _apply_label_eligibility(
    result: AdmissionResult,
    policy: EffectiveLabelPolicy,
) -> AdmissionResult:
    if result.status is AdmissionStatus.rejected:
        return result
    normalized_label = _effective_label_key(result)
    allowed = None if policy.allowed_labels is None else label_keys(policy.allowed_labels)
    if (
        not normalized_label
        or is_reserved_entity_label(normalized_label)
        or not in_label_scope(normalized_label, excluded=label_keys(policy.excluded_labels), allowed=allowed)
    ):
        return AdmissionResult(
            observation_ref=result.observation_ref,
            route=result.route,
            status=AdmissionStatus.rejected,
            reason=AdmissionReason.ineligible_label,
            score=result.score,
        )
    return result.model_copy(update={"effective_label": normalized_label})


def _resolve_repeated_aliases(
    decisions: Sequence[RawValidationDecisionSchema],
    assigned_aliases: Collection[str],
) -> tuple[dict[str, RawValidationDecisionSchema], int, set[str]]:
    """Resolve a response that answers an assigned alias more than once.

    Answers agree when they carry the same decision and, for a relabel, the same proposed label under the label
    fold admission applies (:func:`normalize_entity_label`). Agreeing answers resolve to the first one, score
    included. Any disagreement, a missing decision beside a given one among them, puts the alias in the returned
    conflict set; admission keeps that span as a fallback under its detected label. Unknown aliases are ignored.

    Returns the decision per resolved alias, the count of repeated aliases that agreed, and the conflicting aliases.
    """
    assigned = set(assigned_aliases)
    answers: dict[str, list[RawValidationDecisionSchema]] = defaultdict(list)
    for decision in decisions:
        if decision.id in assigned:
            answers[decision.id].append(decision)

    def answer_key(decision: RawValidationDecisionSchema) -> tuple[object, str]:
        label = normalize_entity_label(decision.proposed_label) if decision.decision is ValidationChoice.reclass else ""
        return decision.decision, label

    resolved: dict[str, RawValidationDecisionSchema] = {}
    agreed = 0
    conflicting: set[str] = set()
    for alias, given in answers.items():
        if len({answer_key(decision) for decision in given}) > 1:
            conflicting.add(alias)
            continue
        agreed += len(given) > 1
        resolved[alias] = given[0]
    return resolved, agreed, conflicting


def _admit_llm_observation(
    *,
    observation: Observation,
    decision: RawValidationDecisionSchema | None,
    protected: bool = False,
    conflicting: bool = False,
) -> AdmissionResult:
    observation_ref = observation.ref
    if decision is None or decision.decision is None:
        return AdmissionResult(
            observation_ref=observation_ref,
            route=observation.admission_route,
            status=AdmissionStatus.fallback_protected,
            effective_label=observation.label,
            reason=AdmissionReason.conflicting_decisions_fallback
            if conflicting
            else AdmissionReason.missing_decision_fallback,
        )
    choice = decision.decision
    if choice is ValidationChoice.drop and protected:
        return AdmissionResult(
            observation_ref=observation_ref,
            route=observation.admission_route,
            status=AdmissionStatus.accepted,
            effective_label=observation.label,
            reason=AdmissionReason.augmenter_protected,
            score=decision.score,
        )
    if choice is ValidationChoice.drop:
        return AdmissionResult(
            observation_ref=observation_ref,
            route=observation.admission_route,
            status=AdmissionStatus.rejected,
            reason=AdmissionReason.validator_drop,
            score=decision.score,
        )
    if choice is ValidationChoice.reclass:
        proposed_label = decision.proposed_label.strip()
        if not proposed_label:
            return AdmissionResult(
                observation_ref=observation_ref,
                route=observation.admission_route,
                status=AdmissionStatus.fallback_protected,
                effective_label=observation.label,
                reason=AdmissionReason.unusable_reclass_fallback,
                score=decision.score,
            )
        return AdmissionResult(
            observation_ref=observation_ref,
            route=observation.admission_route,
            status=AdmissionStatus.accepted,
            effective_label=proposed_label,
            reason=AdmissionReason.validator_reclass,
            score=decision.score,
        )
    return AdmissionResult(
        observation_ref=observation_ref,
        route=observation.admission_route,
        status=AdmissionStatus.accepted,
        effective_label=observation.label,
        reason=AdmissionReason.validator_keep,
        score=decision.score,
    )


def _validate_inventory_entry(observation: Observation, entry: ValidationInventoryEntry) -> None:
    if observation.value != entry.value or observation.label != entry.label or observation.span != entry.span:
        raise ValueError("validation inventory entry does not match its authoritative observation")


def _index_unique(
    items: tuple[_T, ...],
    *,
    key_name: str,
    key: Callable[[_T], str],
) -> dict[str, _T]:
    indexed: dict[str, _T] = {}
    for item in items:
        item_key = key(item)
        if item_key in indexed:
            raise ValueError(f"duplicate {key_name}: {item_key!r}")
        indexed[item_key] = item
    return indexed
