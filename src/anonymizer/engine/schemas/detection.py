# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from collections.abc import Sequence
from enum import StrEnum, auto
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)
from pydantic.json_schema import SkipJsonSchema

from anonymizer.config.base import HiddenInputModel
from anonymizer.engine.schemas.shared import _parse_raw_wrapper
from anonymizer.engine.spans import Positioned, Span


class FrozenStrictModel(BaseModel):
    """Base model that forbids mutation and undeclared fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class SourceTextRef(FrozenStrictModel):
    """Execution-scoped identity for one canonical source-text field."""

    record_id: str = Field(min_length=1)
    field_id: str = Field(min_length=1)


class SourceView(Positioned, FrozenStrictModel):
    """Contiguous canonical source range supplied to a detection component."""

    _noun = "source view"
    _empty = True

    source_text_ref: SourceTextRef
    start_position: int = Field(ge=0)
    end_position: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_geometry(self) -> SourceView:
        self._check_geometry()
        return self


class LocateTier(StrEnum):
    """The tier that located an augmenter value (``value_matching.locate``): the value as spelled, whole words
    (``exact``); the start of a longer word, snapped to the word (``word``); or the value up to normalization form and
    kind of space (``narrow``). ``attached`` is not a ``locate`` tier: it marks a further occurrence of a value found
    at ``exact``, spelled the same with a short particle attached, spanned over the value only
    (``value_matching.attached_spans``)."""

    exact = auto()
    word = auto()
    narrow = auto()
    attached = auto()


class AdmissionRoute(StrEnum):
    llm_validation = auto()
    direct_acceptance = auto()


class ObservationRef(FrozenStrictModel):
    """Immutable reference to one observation within one detector result."""

    detection_result_id: str = Field(min_length=1)
    observation_id: str = Field(min_length=1)


class Observation(Positioned, FrozenStrictModel):
    """One source-bound detector claim before admission."""

    _noun = "observation"

    detection_result_id: str = Field(min_length=1)
    observation_id: str = Field(min_length=1)
    source_text_ref: SourceTextRef
    value: str = Field(min_length=1)
    label: str = Field(min_length=1)
    start_position: int = Field(ge=0)
    end_position: int = Field(gt=0)
    source_kind: str = Field(min_length=1)
    source_instance: str = Field(min_length=1)
    admission_route: AdmissionRoute
    native_score: float | None = Field(default=None, allow_inf_nan=False)
    locate_tier: LocateTier | None = None
    """The tier that located an augmenter observation; None for every other detector (and left out of the dump)."""
    context_verified: bool | None = None
    """For an augmenter observation at tier ``exact``: whether the reply's context for its value matched one of the
    value's exact occurrences (``augmentation.context_matches``); None otherwise (and left out of the dump)."""

    @model_serializer(mode="wrap")
    def _omit_unset_tier(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = handler(self)
        for key in ("locate_tier", "context_verified"):
            if data.get(key) is None:
                data.pop(key, None)
        return data

    @property
    def ref(self) -> ObservationRef:
        """Return the immutable reference to this observation."""
        return ObservationRef(
            detection_result_id=self.detection_result_id,
            observation_id=self.observation_id,
        )

    @model_validator(mode="after")
    def validate_geometry(self) -> Observation:
        self._check_geometry(self.value)
        return self


class DetectionResult(FrozenStrictModel):
    """Successful result of one detector invocation over one source view."""

    detection_result_id: str = Field(min_length=1)
    source_view: SourceView
    source_kind: str = Field(min_length=1)
    source_instance: str = Field(min_length=1)
    observations: tuple[Observation, ...] = ()

    @model_validator(mode="after")
    def validate_result(self) -> DetectionResult:
        observation_ids = [item.observation_id for item in self.observations]
        if len(observation_ids) != len(set(observation_ids)):
            raise ValueError("observation IDs must be unique within a result")
        for observation in self.observations:
            if observation.detection_result_id != self.detection_result_id:
                raise ValueError("observation belongs to another result")
            if observation.source_text_ref != self.source_view.source_text_ref:
                raise ValueError("observation belongs to another source text")
            if observation.source_kind != self.source_kind or observation.source_instance != self.source_instance:
                raise ValueError("observation belongs to another component")
            if observation.span not in self.source_view.span:
                raise ValueError("observation falls outside its source view")
        return self


class DetectionResultBatch(FrozenStrictModel):
    """Independent detector results over the same canonical source view."""

    results: tuple[DetectionResult, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_batch(self) -> DetectionResultBatch:
        if len({result.detection_result_id for result in self.results}) != len(self.results):
            raise ValueError("detection result IDs must be unique within a batch")
        if any(result.source_view != self.source_view for result in self.results):
            raise ValueError("detection results must refer to the same source view")
        return self

    @property
    def source_view(self) -> SourceView:
        """Return the shared canonical source view."""
        return self.results[0].source_view

    @property
    def observations(self) -> tuple[Observation, ...]:
        """Retain every independent claim until terminal admission."""
        return tuple(observation for result in self.results for observation in result.observations)


class EffectiveLabelPolicy(FrozenStrictModel):
    """Resolved label scope attached to a detection or validation request."""

    allowed_labels: tuple[str, ...] | None = None
    excluded_labels: tuple[str, ...] = ()

    @classmethod
    def from_labels(
        cls,
        *,
        allowed_labels: Sequence[str] | None,
        excluded_labels: Sequence[str] | None,
    ) -> EffectiveLabelPolicy:
        """Build an immutable policy from the detection configuration's label lists."""
        return cls(
            allowed_labels=tuple(allowed_labels) if allowed_labels is not None else None,
            excluded_labels=tuple(excluded_labels or ()),
        )


class ValidationInventoryEntry(Positioned, FrozenStrictModel):
    """Authoritative request-local mapping from an alias to an observation."""

    _noun = "inventory entry"

    alias: str = Field(pattern=r"^c[1-9][0-9]*$")
    conflict_group_id: str | None = Field(default=None, pattern=r"^g[1-9][0-9]*$")
    observation_ref: ObservationRef
    value: str = Field(min_length=1)
    label: str = Field(min_length=1)
    start_position: int = Field(ge=0)
    end_position: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_geometry(self) -> ValidationInventoryEntry:
        self._check_geometry(self.value)
        return self


class ValidationRequestInventory(FrozenStrictModel):
    """Immutable authority map for one logical validation request."""

    request_id: str = Field(min_length=1)
    source_text_ref: SourceTextRef
    context_view: SourceView
    source_context: str
    effective_label_policy: EffectiveLabelPolicy
    entries: tuple[ValidationInventoryEntry, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_inventory(self) -> ValidationRequestInventory:
        aliases = [entry.alias for entry in self.entries]
        if len(aliases) != len(set(aliases)):
            raise ValueError("request-local aliases must be unique")
        observation_refs = [entry.observation_ref for entry in self.entries]
        if len(observation_refs) != len(set(observation_refs)):
            raise ValueError("request-local observation references must be unique")
        if self.context_view.source_text_ref != self.source_text_ref:
            raise ValueError("context view belongs to another source text")
        if len(self.source_context) != self.context_view.span.length:
            raise ValueError("context text does not match its source view")
        if any(entry.span not in self.context_view.span for entry in self.entries):
            raise ValueError("inventory entry falls outside its context")
        return self


class AdmissionStatus(StrEnum):
    """Terminal admission outcome for one observation.

    ``accepted`` means the observation was explicitly admitted, either by a
    validator keep/reclass decision or by a route that bypasses validation.
    ``rejected`` means the observation was not admitted because the validator
    dropped it or its label or route is ineligible. ``fallback_protected`` means
    the validator returned no usable decision (the alias was omitted, or
    reclass had no label), so the exact original span and label are retained
    for privacy. Fallback is not acceptance and grants no accepted provenance.
    """

    accepted = auto()
    rejected = auto()
    fallback_protected = auto()


class AdmissionReason(StrEnum):
    validator_keep = auto()
    validator_reclass = auto()
    validator_drop = auto()
    missing_decision_fallback = auto()
    unusable_reclass_fallback = auto()
    conflicting_decisions_fallback = auto()
    direct_acceptance = auto()
    augmenter_protected = auto()  # a validator drop of a protected augmenter value, kept with its proposed label
    seed_direct_acceptance = auto()  # an augmenter seed twin of a directly accepted observation, accepted with it
    ineligible_reclass_fallback = auto()  # a protected value reclassed to an ineligible label keeps its proposed label
    ineligible_label = auto()
    missing_regex_evidence = auto()


class AdmissionResult(FrozenStrictModel):
    """Terminal admission outcome for one observation."""

    observation_ref: ObservationRef
    route: AdmissionRoute
    status: AdmissionStatus
    effective_label: str | None = None
    reason: AdmissionReason
    score: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    """The validator's score from its decision, when it gave a usable one; recorded only, nothing reads it."""

    @model_validator(mode="after")
    def validate_result(self) -> AdmissionResult:
        accepted_reasons = {
            AdmissionReason.validator_keep,
            AdmissionReason.validator_reclass,
            AdmissionReason.direct_acceptance,
            AdmissionReason.augmenter_protected,
            AdmissionReason.seed_direct_acceptance,
        }
        rejected_reasons = {
            AdmissionReason.validator_drop,
            AdmissionReason.ineligible_label,
            AdmissionReason.missing_regex_evidence,
        }
        fallback_reasons = {
            AdmissionReason.missing_decision_fallback,
            AdmissionReason.unusable_reclass_fallback,
            AdmissionReason.ineligible_reclass_fallback,
            AdmissionReason.conflicting_decisions_fallback,
        }
        llm_reasons = {
            AdmissionReason.validator_keep,
            AdmissionReason.validator_reclass,
            AdmissionReason.validator_drop,
            AdmissionReason.augmenter_protected,
            AdmissionReason.seed_direct_acceptance,
            *fallback_reasons,
        }
        direct_reasons = {AdmissionReason.direct_acceptance}
        if self.status is AdmissionStatus.rejected:
            if self.effective_label is not None:
                raise ValueError("a rejected result has no effective label")
            valid_reasons = rejected_reasons
        elif not self.effective_label:
            raise ValueError("a retained result requires an effective label")
        elif self.status is AdmissionStatus.accepted:
            valid_reasons = accepted_reasons
        else:
            valid_reasons = fallback_reasons
        if self.reason not in valid_reasons:
            raise ValueError("admission reason does not match its status")
        if self.reason in llm_reasons and self.route is not AdmissionRoute.llm_validation:
            raise ValueError("validator reason requires LLM validation")
        if self.reason in direct_reasons and self.route is not AdmissionRoute.direct_acceptance:
            raise ValueError("direct reason requires direct acceptance")
        return self


class AdmissionResults(FrozenStrictModel):
    """Ordered terminal admission outcomes for one detection execution."""

    results: tuple[AdmissionResult, ...] = ()

    @model_validator(mode="after")
    def validate_unique_observations(self) -> AdmissionResults:
        references = [item.observation_ref for item in self.results]
        if len(references) != len(set(references)):
            raise ValueError("admission results must contain each observation at most once")
        return self


class AcceptedOrigin(FrozenStrictModel):
    """Explicitly accepted origin retained as candidate provenance."""

    observation_ref: ObservationRef
    source_kind: str = Field(min_length=1)
    source_instance: str = Field(min_length=1)
    route: AdmissionRoute


class NativeScore(FrozenStrictModel):
    """Source-native score tied to the observation that produced it."""

    observation_ref: ObservationRef
    source_kind: str = Field(min_length=1)
    source_instance: str = Field(min_length=1)
    score: float = Field(allow_inf_nan=False)


class AdmittedCandidate(Positioned, FrozenStrictModel):
    """Eligible protection candidate produced after observation admission."""

    _noun = "candidate"

    source_text_ref: SourceTextRef
    value: str = Field(min_length=1)
    label: str = Field(min_length=1)
    start_position: int = Field(ge=0)
    end_position: int = Field(gt=0)
    lineage: tuple[ObservationRef, ...] = Field(min_length=1)
    accepted_origins: tuple[AcceptedOrigin, ...] = ()
    native_scores: tuple[NativeScore, ...] = ()
    has_fallback_protection: bool
    protect_only: bool = False
    """Admitted only because ``augmenter_values="protect"`` kept a value the validator would not have kept."""

    @property
    def has_explicit_acceptance(self) -> bool:
        """Whether at least one origin explicitly admitted this candidate."""
        return bool(self.accepted_origins)

    @model_validator(mode="after")
    def validate_candidate(self) -> AdmittedCandidate:
        self._check_geometry(self.value)
        if not (self.has_explicit_acceptance or self.has_fallback_protection):
            raise ValueError("candidate requires an admitted protection state")
        lineage = set(self.lineage)
        accepted_origin_refs = {origin.observation_ref for origin in self.accepted_origins}
        if not accepted_origin_refs <= lineage:
            raise ValueError("accepted origins must reference candidate lineage")
        native_score_refs = {score.observation_ref for score in self.native_scores}
        if not native_score_refs <= accepted_origin_refs:
            raise ValueError("native scores must reference accepted origins")
        return self


class AdmittedCandidates(FrozenStrictModel):
    """Ordered admitted candidates carried between detection stages."""

    candidates: tuple[AdmittedCandidate, ...] = ()


class ValidationChoice(StrEnum):
    keep = auto()
    reclass = auto()
    drop = auto()


class EntitySchema(BaseModel):
    """Canonical entity span used across workflow columns."""

    id: str = Field(default="")
    value: str = Field(default="")
    label: str = Field(default="")
    start_position: int = Field(default=0)
    end_position: int = Field(default=0)
    score: float = Field(default=0.0)
    source: str = Field(default="detector")

    def span_in(self, text: str) -> Span | None:
        """The entity's range in ``text`` when it is a non-empty range of it, else ``None``: the entity stays lenient
        and a reader that needs a range asks here."""
        return Span.in_text(self.start_position, self.end_position, text)


class EntitiesSchema(BaseModel):
    """Canonical ``{"entities": [...]}`` wrapper for entity spans."""

    entities: list[EntitySchema] = Field(default_factory=list)

    @classmethod
    def from_raw(cls, raw: object, *, strict: bool = False) -> EntitiesSchema:
        return _parse_raw_wrapper(cls, raw, "entities", strict=strict)


class ValidationCandidateSchema(BaseModel):
    id: str = Field(default="")
    value: str = Field(default="")
    label: str = Field(default="")
    context_before: str = Field(default="")
    context_after: str = Field(default="")


class ValidationCandidatesSchema(BaseModel):
    candidates: list[ValidationCandidateSchema] = Field(default_factory=list)

    @classmethod
    def from_raw(cls, raw: object) -> ValidationCandidatesSchema:
        return _parse_raw_wrapper(cls, raw, "candidates", fallback_keys=("entities",))


class RawValidationDecisionSchema(BaseModel):
    id: str = Field(default="")
    decision: ValidationChoice | None = None
    proposed_label: str = Field(default="")
    reason: str | None = None
    # Hidden from the JSON schema, so the validator prompt does not ask for it; read when a response gives it.
    score: SkipJsonSchema[float | None] = None

    @field_validator("score", mode="before")
    @classmethod
    def drop_unusable_score(cls, value: object) -> float | None:
        """A score that is not a finite number in [0, 1] becomes None rather than failing the decision."""
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            return None
        try:
            score = float(value)
        except (ValueError, OverflowError):
            return None
        return score if math.isfinite(score) and 0.0 <= score <= 1.0 else None

    @field_validator("proposed_label", mode="before")
    @classmethod
    def normalize_null_proposed_label(cls, value: object) -> object:
        """Treat an explicit JSON null like an omitted optional response field."""
        return "" if value is None else value


class RawValidationDecisionsSchema(BaseModel):
    decisions: list[RawValidationDecisionSchema] = Field(default_factory=list)

    @classmethod
    def from_raw(cls, raw: object) -> RawValidationDecisionsSchema:
        return _parse_raw_wrapper(cls, raw, "decisions")


class ValidationRequestDecisionSet(FrozenStrictModel):
    """Parsed validator response bound to the request that authorized it."""

    request_id: str = Field(min_length=1)
    decisions: tuple[RawValidationDecisionSchema, ...] = ()


class ValidationRequestDecisionSets(FrozenStrictModel):
    """Ordered validator responses for one row's logical validation pass."""

    responses: tuple[ValidationRequestDecisionSet, ...] = ()


class ValidationSkeletonDecisionSchema(BaseModel):
    id: str = Field(default="")
    value: str = Field(default="")
    label: str = Field(default="")
    decision: ValidationChoice | None = None
    proposed_label: str | None = None
    reason: str | None = None


class ValidationSkeletonSchema(BaseModel):
    decisions: list[ValidationSkeletonDecisionSchema] = Field(default_factory=list)

    @classmethod
    def from_raw(cls, raw: object) -> ValidationSkeletonSchema:
        return _parse_raw_wrapper(cls, raw, "decisions")


class ValidationDecisionSchema(BaseModel):
    """Per-entity validation decision from the LLM validator."""

    id: str
    value: str = Field(default="", description="Entity value (echoed from skeleton)")
    label: str = Field(default="", description="Entity label (echoed from skeleton)")
    decision: ValidationChoice
    proposed_label: str = Field(
        default="",
        description="Correct label when decision is 'reclass', otherwise empty",
    )
    reason: str | None = None


class ValidationDecisionsSchema(BaseModel):
    decisions: list[ValidationDecisionSchema] = Field(default_factory=list)


class AugmenterItem(BaseModel):
    """One pair as the augmenter writes it, with the text right before and after one occurrence of the value. Lenient:
    an item with a blank or missing value is dropped when the reply is parsed, missing context is empty, and any other
    key is ignored; an item with a blank or missing label makes the whole reply malformed."""

    model_config = ConfigDict(extra="ignore")

    value: str = ""
    context_before: str = ""
    context_after: str = ""
    label: str = ""


class AugmenterResponse(BaseModel):
    """The augmenter reply: ``{"entities": [{"value": ..., "context_before": ..., "context_after": ..., "label":
    ...}]}``; its JSON schema, with both context keys required, is what a constrained request sends."""

    model_config = ConfigDict(extra="ignore")

    entities: list[AugmenterItem] = Field(default_factory=list)


class Placement(StrEnum):
    """Where an augmenter pair landed: found in the text (``located``), not found but equal to a seed observation's
    text (``known``), or neither (``unlocated``)."""

    located = auto()
    known = auto()
    unlocated = auto()


class PlacedProposal(BaseModel):
    """One distinct augmenter pair as the engine placed it: the tier that located it and how many occurrences. For a
    value located at ``exact``, ``occurrences`` also counts its occurrences with a particle attached (tier
    ``attached``)."""

    value: str
    label: str
    placement: Placement
    tier: LocateTier | None = None
    occurrences: int = 0
    context_verified: bool | None = None
    """For a value located at ``exact``: whether the context of one of its items matched one of its exact occurrences;
    None at every other placement and tier."""


class PlacedProposals(BaseModel):
    """The augmenter trace for one row: each distinct pair placed, and the items dropped at parse. On a Record read
    in views, ``items`` and ``ineligible`` are summed across the views' replies."""

    entities: list[PlacedProposal] = Field(default_factory=list)
    items: int = 0
    ineligible: int = 0


class LatentCategory(StrEnum):
    latent_identifier = auto()


class LatentConfidence(StrEnum):
    high = auto()
    medium = auto()


class LatentEntitySchema(HiddenInputModel):
    model_config = ConfigDict(hide_input_in_errors=True)  # its fields hold record text

    category: LatentCategory
    label: str = Field(
        min_length=1,
        description=(
            "General category/class of the inference in snake_case "
            "(e.g., employer, specific_institution, home_location, medication, health_condition)"
        ),
    )
    value: str = Field(
        min_length=1,
        description="Concise inferred value (generalize if not pinned down strongly by evidence)",
    )
    confidence: LatentConfidence
    evidence: list[str] = Field(
        min_length=1,
        max_length=2,
        description="One or two short quotes from the text that support this inference",
    )
    rationale: str = Field(
        min_length=20,
        max_length=250,
        description="One sentence explaining the inference without adding new facts",
    )


class LatentEntitiesSchema(BaseModel):
    latent_entities: list[LatentEntitySchema] = Field(default_factory=list)


class EntityByValueSchema(BaseModel):
    value: str = Field(default="")
    labels: list[str] = Field(default_factory=list)


class EntitiesByValueSchema(BaseModel):
    entities_by_value: list[EntityByValueSchema] = Field(default_factory=list)

    @classmethod
    def from_raw(cls, raw: object) -> EntitiesByValueSchema:
        return _parse_raw_wrapper(cls, raw, "entities_by_value", fallback_keys=("entities",))
