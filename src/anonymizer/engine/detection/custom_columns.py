# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Custom column generators for the entity detection workflow.

Each function is a single step in the NDD pipeline defined by
``EntityDetectionWorkflow.detect_and_validate_entities``.  They use the
``@custom_column_generator`` decorator so DataDesigner can execute them
as row-level transforms between LLM calls.
"""

from __future__ import annotations

import json
from typing import Any

from data_designer.config import custom_column_generator

from anonymizer.config.entity_labels import in_label_scope, label_keys, normalize_entity_label
from anonymizer.engine.constants import (
    AUGMENTATION_DETECTION_RESULT_ID,
    COL_ADMISSION_RESULTS,
    COL_ADMITTED_CANDIDATES,
    COL_AUGMENTATION_ADMISSION_RESULTS,
    COL_AUGMENTATION_DETECTION_RESULT,
    COL_AUGMENTED_CANDIDATES,
    COL_DETECTED_ENTITIES,
    COL_DETECTOR_ORIGINS,
    COL_DETECTOR_SOURCE,
    COL_INITIAL_TAGGED_TEXT,
    COL_MERGED_ENTITIES,
    COL_RAW_DETECTED,
    COL_RECONCILED_CANDIDATES,
    COL_REGEX_DETECTION_RESULTS,
    COL_SEED_DETECTION_RESULT,
    COL_SEED_ENTITIES,
    COL_SEED_ENTITIES_JSON,
    COL_SEED_VALIDATION_CANDIDATES,
    COL_TAG_NOTATION,
    COL_TAGGED_TEXT,
    COL_TEXT,
    COL_VALIDATION_CANDIDATES,
    COL_VALIDATION_DECISIONS,
    COL_VALIDATION_INVENTORIES,
    DETECTOR_LABEL_MAP,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.admission import apply_validation_admission
from anonymizer.engine.detection.backend import (
    _extract_raw_entities,
    _GlinerDetectionBackend,
    load_seed_detection_results,
    screen_raw_entity,
)
from anonymizer.engine.detection.candidates import (
    coalesce_exact_candidates,
    materialize_admitted_candidates,
    reconcile_candidates,
    representative_source,
)
from anonymizer.engine.detection.postprocess import (
    EntitySpan,
    build_conflict_aware_tagged_text,
    build_tagged_text,
    build_validation_candidates,
    get_tag_notation,
    project_detection_result_to_entity_spans,
)
from anonymizer.engine.schemas import (
    AdmissionResults,
    AdmittedCandidate,
    AdmittedCandidates,
    EffectiveLabelPolicy,
    EntitiesSchema,
    SourceTextRef,
    SourceView,
    ValidationCandidatesSchema,
    ValidationRequestDecisionSets,
    ValidationRequestInventory,
)


@custom_column_generator(required_columns=[COL_TEXT])
def prepare_detector_source(row: dict[str, Any]) -> dict[str, Any]:
    """Preserve exact source text through DataDesigner's automatic JSON decoding.

    DataDesigner decodes JSON-valued columns before rendering LLM prompts.
    Encoding an outer object lets it decode that object while leaving the
    original source string, including JSON formatting and escapes, untouched.
    """
    row[COL_DETECTOR_SOURCE] = json.dumps({"text": row[COL_TEXT]}, ensure_ascii=False)
    return row


_DetectorKey = tuple[object, object, str]


def _publish_read_support(row: dict[str, Any], columns: list[str], positions: dict[int, int]) -> None:
    """Follow read support through alias fan-in, backend sorting and regex filtering to seed observations."""
    origins = json.loads(row[COL_DETECTOR_ORIGINS]) if len(columns) > 1 else None
    for alias, column in enumerate(columns):
        reads = json.loads(row[f"{column}__raw"])
        for read in reads:
            raw = read["support"]
            merged = raw if origins is None else (origins[alias].get(str(i)) for i in raw)
            read["support"] = sorted({positions[i] for i in merged if i in positions})
        row[column] = json.dumps(reads)


def combine_detector_outputs(
    row: dict[str, Any],
    *,
    detector_raw_columns: list[str],
    allowed_entity_labels: list[str] | None = None,
    excluded_entity_labels: list[str] | None = None,
) -> dict[str, Any]:
    """Fan-in for several entity detectors: combine their raw outputs into ``COL_RAW_DETECTED``.

    Each entity's label is mapped through ``DETECTOR_LABEL_MAP`` (fixed-taxonomy detectors such as PII-Tracer
    report ``private_person`` and the like), then entities outside the label scope (``allowed_entity_labels`` when
    labels are strict, ``excluded_entity_labels`` always) are dropped. Outputs are concatenated in detector order;
    an entity two detectors report at the same offsets with the same label is kept once, with its highest score.
    Each entity is screened against the Record text by ``screen_raw_entity`` before it is ranked, as the detector
    backend screens it later: one the backend would skip is dropped here so it cannot outrank a usable report, and
    one whose text does not match its source span raises whatever its score.
    Overlapping or same-span entities with different labels are all kept: the validator and
    ``reconcile_candidates`` decide between them, as they do for one detector call's overlapping alternatives. The
    required columns are the configured detector columns, so this is not a ``custom_column_generator``;
    ``DetectionTransformConfig`` declares them.
    """
    allowed = label_keys(allowed_entity_labels) if allowed_entity_labels is not None else None
    excluded = label_keys(excluded_entity_labels)
    text = str(row.get(COL_TEXT, ""))
    combined: dict[_DetectorKey, dict[str, object]] = {}
    full_names: set[_DetectorKey] = set()
    # The best report per key from an origin the full-name rule does not cover; it survives that rule.
    independent: dict[_DetectorKey, dict[str, object]] = {}
    origins: list[dict[int, tuple[_DetectorKey, bool]]] = []
    for column in detector_raw_columns:
        origins.append({})
        for index, entity in enumerate(_extract_raw_entities(row.get(column, ""))):
            raw_label = entity.get("label")
            if not isinstance(raw_label, str) or not raw_label.strip():
                continue
            native = normalize_entity_label(raw_label)
            label = DETECTOR_LABEL_MAP.get(native, raw_label.strip())
            if not in_label_scope(label, excluded=excluded, allowed=allowed):
                continue
            entity = {**entity, "label": label}
            if screen_raw_entity(entity, text) is None:
                continue
            key = (entity.get("start"), entity.get("end"), normalize_entity_label(label))
            origins[-1][index] = key, native == FULL_NAME_DETECTOR_LABEL
            if native == FULL_NAME_DETECTOR_LABEL:
                full_names.add(key)
            elif key not in independent or _raw_score(entity) > _raw_score(independent[key]):
                independent[key] = entity
            kept = combined.get(key)
            if kept is None or _raw_score(entity) > _raw_score(kept):
                combined[key] = entity
    # A full-name report another detector already split into name parts is dropped: the parts carry finer labels,
    # and reconciliation would otherwise prefer the longer span with a coarse first_name label. The rule covers the
    # full-name origins only: an independent report of the same span and label keeps its place.
    name_parts = [
        (start, end)
        for (start, end, label), entity in combined.items()
        if label in _NAME_PART_LABELS and isinstance(start, int) and isinstance(end, int)
    ]
    suppressed = set()
    for key in full_names:
        start, end, _ = key
        if isinstance(start, int) and isinstance(end, int) and _covered(text, start, end, name_parts, key):
            suppressed.add(key)
            if key in independent:
                combined[key] = independent[key]
            else:
                combined.pop(key, None)
    order = {key: i for i, key in enumerate(combined)}
    row[COL_DETECTOR_ORIGINS] = json.dumps(
        [
            {i: order[key] for i, (key, coarse) in items.items() if key in order and not (coarse and key in suppressed)}
            for items in origins
        ]
    )
    row[COL_RAW_DETECTED] = json.dumps({"entities": list(combined.values())}, ensure_ascii=False)
    return row


FULL_NAME_DETECTOR_LABEL = "private_person"
_NAME_PART_LABELS = frozenset({"first_name", "last_name"})


def _covered(text: str, start: int, end: int, parts: list[tuple[int, int]], key: _DetectorKey) -> bool:
    """Whether every non-space character of ``text[start:end]`` lies in some other span of ``parts``."""
    others = [(s, e) for s, e in parts if (s, e) != (key[0], key[1])]
    if not others or not 0 <= start < end <= len(text):
        return False
    return all(
        text[i].isspace() or not text[i].isalnum() or any(s <= i < e for s, e in others) for i in range(start, end)
    )


def _raw_score(entity: dict[str, object]) -> float:
    score = entity.get("score")
    return float(score) if isinstance(score, (int, float)) and not isinstance(score, bool) else float("-inf")


@custom_column_generator(
    required_columns=[RECORD_ID_COLUMN, COL_TEXT, COL_RAW_DETECTED, COL_REGEX_DETECTION_RESULTS],
    side_effect_columns=[COL_SEED_DETECTION_RESULT, COL_TAG_NOTATION],
)
def parse_detected_entities(
    row: dict[str, Any],
    *,
    detection_result_id: str,
    source_instance: str,
    reads_columns: list[str] | None = None,
    regex_constrained_entity_labels: list[str] | None = None,
) -> dict[str, Any]:
    """Parse detector payload and produce seed entities."""
    text = str(row.get(COL_TEXT, ""))
    source_text_ref = SourceTextRef(
        record_id=str(row[RECORD_ID_COLUMN]),
        field_id=COL_TEXT,
    )
    raw_indices: list[int] = []
    detection_result = _GlinerDetectionBackend(source_instance=source_instance).to_detection_result(
        detection_result_id=detection_result_id,
        source_view=SourceView(
            source_text_ref=source_text_ref,
            start_position=0,
            end_position=len(text),
        ),
        canonical_text=text,
        raw_output=row.get(COL_RAW_DETECTED, ""),
        raw_indices=raw_indices,
    )
    constrained = label_keys(regex_constrained_entity_labels)
    kept = []
    positions = {}
    for index, observation in zip(raw_indices, detection_result.observations, strict=True):
        if in_label_scope(observation.label, excluded=constrained):
            positions[index] = len(kept)
            kept.append(observation)
    detection_result = detection_result.model_copy(update={"observations": tuple(kept)})
    _publish_read_support(row, reads_columns or [], positions)
    row[COL_SEED_DETECTION_RESULT] = detection_result.model_dump(mode="json")
    entities = [
        entity
        for result in load_seed_detection_results(row).results
        for entity in project_detection_result_to_entity_spans(result)
    ]
    seed_entities = [entity.as_dict() for entity in entities]
    row[COL_SEED_ENTITIES] = EntitiesSchema(entities=seed_entities).model_dump(mode="json")
    row[COL_TAG_NOTATION] = get_tag_notation(text=text)
    return row


@custom_column_generator(
    required_columns=[
        COL_TEXT,
        COL_ADMITTED_CANDIDATES,
        COL_AUGMENTED_CANDIDATES,
    ],
    side_effect_columns=[COL_RECONCILED_CANDIDATES, COL_VALIDATION_CANDIDATES],
)
def merge_and_build_candidates(row: dict[str, Any]) -> dict[str, Any]:
    """Reconcile the admitted candidates (detector, regex and augmenter, admitted in one pass), then build legacy
    projections.

    Contract:
    - Both input candidate columns store an ``AdmittedCandidates`` payload.
    - ``COL_MERGED_ENTITIES`` stores an ``EntitiesSchema`` payload.
    - ``COL_VALIDATION_CANDIDATES`` stores ``ValidationCandidatesSchema`` payloads.
    """
    text = str(row.get(COL_TEXT, ""))
    admitted = AdmittedCandidates.model_validate(row[COL_ADMITTED_CANDIDATES]).candidates
    augmented = AdmittedCandidates.model_validate(row.get(COL_AUGMENTED_CANDIDATES, {})).candidates
    reconciled = reconcile_candidates(coalesce_exact_candidates((*admitted, *augmented)))
    row[COL_RECONCILED_CANDIDATES] = AdmittedCandidates(candidates=reconciled).model_dump(mode="json")
    merged = _project_admitted_candidates(reconciled)
    merged_entities = [entity.as_dict() for entity in merged]
    row[COL_MERGED_ENTITIES] = EntitiesSchema(entities=merged_entities).model_dump(mode="json")
    row[COL_VALIDATION_CANDIDATES] = ValidationCandidatesSchema(
        candidates=build_validation_candidates(text=text, entities=merged)
    ).model_dump(mode="json")
    return row


@custom_column_generator(
    required_columns=[
        COL_TEXT,
        COL_SEED_DETECTION_RESULT,
        COL_AUGMENTATION_DETECTION_RESULT,
        COL_ADMISSION_RESULTS,
        COL_REGEX_DETECTION_RESULTS,
    ],
    side_effect_columns=[
        COL_ADMITTED_CANDIDATES,
        COL_AUGMENTED_CANDIDATES,
        COL_INITIAL_TAGGED_TEXT,
        COL_SEED_ENTITIES_JSON,
    ],
)
def apply_validation_to_seed_entities(row: dict[str, Any]) -> dict[str, Any]:
    """Materialize retained detector observations from terminal admission state."""
    text = str(row.get(COL_TEXT, ""))
    candidates = coalesce_exact_candidates(
        materialize_admitted_candidates(
            canonical_text=text,
            detection_result=load_seed_detection_results(row),
            admission_results=AdmissionResults.model_validate(row[COL_ADMISSION_RESULTS]),
        )
    )
    validated_seed = _project_admitted_candidates(candidates)
    # The measurement baseline is the pre-augmenter view: drop candidates whose every lineage ref comes from the
    # augmenter's result. Provenance, not the source label, decides: a protect-mode augmenter value can be "fallback".
    pre_augmenter = tuple(
        candidate
        for candidate in candidates
        if any(ref.detection_result_id != AUGMENTATION_DETECTION_RESULT_ID for ref in candidate.lineage)
    )
    # Keep the two historical projections disjoint. A seed twin already carries both origins after coalescing.
    augmented = tuple(
        candidate
        for candidate in candidates
        if all(ref.detection_result_id == AUGMENTATION_DETECTION_RESULT_ID for ref in candidate.lineage)
    )
    row[COL_ADMITTED_CANDIDATES] = AdmittedCandidates(candidates=pre_augmenter).model_dump(mode="json")
    row[COL_AUGMENTED_CANDIDATES] = AdmittedCandidates(candidates=augmented).model_dump(mode="json")
    row[COL_SEED_ENTITIES_JSON] = json.dumps(
        [entity.as_dict() for entity in _project_admitted_candidates(pre_augmenter)]
    )
    row[COL_INITIAL_TAGGED_TEXT] = build_conflict_aware_tagged_text(text=text, entities=validated_seed)
    return row


@custom_column_generator(
    required_columns=[COL_TEXT, COL_SEED_ENTITIES],
)
def prepare_validation_inputs(row: dict[str, Any]) -> dict[str, Any]:
    """Build seed candidate context for measurement, not validator prompt rendering."""
    text = str(row.get(COL_TEXT, ""))
    seed_spans = _parse_entity_spans(row.get(COL_SEED_ENTITIES, {}))
    row[COL_SEED_VALIDATION_CANDIDATES] = ValidationCandidatesSchema(
        candidates=build_validation_candidates(text=text, entities=seed_spans)
    ).model_dump(mode="json")
    return row


@custom_column_generator(
    required_columns=[
        COL_SEED_DETECTION_RESULT,
        COL_AUGMENTATION_DETECTION_RESULT,
        COL_VALIDATION_DECISIONS,
        COL_VALIDATION_INVENTORIES,
        COL_REGEX_DETECTION_RESULTS,
    ],
    side_effect_columns=[COL_AUGMENTATION_ADMISSION_RESULTS],
)
def admit_validation_decisions(
    row: dict[str, Any],
    *,
    allowed_entity_labels: list[str] | None = None,
    excluded_entity_labels: list[str] | None = None,
    regex_constrained_entity_labels: list[str] | None = None,
    augmenter_protected_labels: list[str] | None = None,
) -> dict[str, Any]:
    """Admit observations under the configured label policy, checking inventory agreement."""
    detection_result = load_seed_detection_results(row)
    inventories = tuple(ValidationRequestInventory.model_validate(item) for item in row[COL_VALIDATION_INVENTORIES])
    admission_results = apply_validation_admission(
        detection_result=detection_result,
        inventories=inventories,
        decision_sets=ValidationRequestDecisionSets.model_validate(row[COL_VALIDATION_DECISIONS]),
        effective_label_policy=EffectiveLabelPolicy.from_labels(
            allowed_labels=allowed_entity_labels,
            excluded_labels=excluded_entity_labels,
        ),
        regex_constrained_entity_labels=regex_constrained_entity_labels or (),
        protected_labels=augmenter_protected_labels,
    )
    row[COL_ADMISSION_RESULTS] = AdmissionResults(results=admission_results).model_dump(mode="json")
    # Historical trace clients audit augmenter observations against their own result id.
    row[COL_AUGMENTATION_ADMISSION_RESULTS] = AdmissionResults(
        results=tuple(
            a for a in admission_results if a.observation_ref.detection_result_id == AUGMENTATION_DETECTION_RESULT_ID
        )
    ).model_dump(mode="json")
    return row


@custom_column_generator(
    required_columns=[COL_TEXT, COL_RECONCILED_CANDIDATES],
    side_effect_columns=[COL_TAGGED_TEXT],
)
def finalize_entities(row: dict[str, Any]) -> dict[str, Any]:
    """Publish the occurrence-specific candidates selected by reconciliation."""
    text = str(row.get(COL_TEXT, ""))
    reconciled = AdmittedCandidates.model_validate(row[COL_RECONCILED_CANDIDATES]).candidates
    finalized = _project_admitted_candidates(reconciled)
    row[COL_DETECTED_ENTITIES] = EntitiesSchema(entities=[entity.as_dict() for entity in finalized]).model_dump(
        mode="json"
    )
    row[COL_TAGGED_TEXT] = build_tagged_text(text=text, entities=finalized)
    return row


def _parse_entity_spans(raw_payload: object) -> list[EntitySpan]:
    parsed = EntitiesSchema.from_raw(raw_payload)
    return [
        EntitySpan(
            entity_id=e.id,
            value=e.value,
            label=e.label,
            start_position=e.start_position,
            end_position=e.end_position,
            score=e.score,
            source=e.source,
        )
        for e in parsed.entities
    ]


def _project_admitted_candidates(candidates: tuple[AdmittedCandidate, ...]) -> list[EntitySpan]:
    """Project provenance-bearing candidates into the legacy entity payload."""
    projected: list[EntitySpan] = []
    for candidate in candidates:
        source = representative_source(candidate)
        projected.append(
            EntitySpan(
                entity_id=f"{candidate.label}_{candidate.start_position}_{candidate.end_position}",
                value=candidate.value,
                label=candidate.label,
                start_position=candidate.start_position,
                end_position=candidate.end_position,
                score=max((score.score for score in candidate.native_scores), default=0.0),
                source="detector" if source == "initial_detector" else source,
            )
        )
    return projected
