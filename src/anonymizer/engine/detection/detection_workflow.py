# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import pandas as pd
from data_designer.config.base import SkipConfig
from data_designer.config.column_configs import LLMStructuredColumnConfig, LLMTextColumnConfig
from data_designer.config.column_types import ColumnConfigT
from data_designer.config.config_builder import DataDesignerConfigBuilder
from data_designer.config.models import ModelConfig

from anonymizer.config.entity_labels import in_label_scope, label_keys
from anonymizer.config.models import DetectionModelSelection
from anonymizer.config.options import DetectionOptions, RunContext
from anonymizer.config.rewrite import PrivacyGoal
from anonymizer.engine.constants import (
    COL_ADMISSION_RESULTS,
    COL_AUGMENTED_ENTITIES,
    COL_DETECTED_ENTITIES,
    COL_DETECTOR_SOURCE,
    COL_ENTITIES_BY_VALUE,
    COL_FINAL_ENTITIES,
    COL_LATENT_ENTITIES,
    COL_MERGED_ENTITIES,
    COL_RAW_DETECTED,
    COL_RAW_DETECTED_GROUP_PREFIX,
    COL_REGEX_ENTITIES,
    COL_SEED_ENTITIES,
    COL_SEED_ENTITIES_JSON,
    COL_SEED_VALIDATION_CANDIDATES,
    COL_TEXT,
    COL_VALIDATION_DECISIONS,
    RECORD_ID_COLUMN,
    SEED_DETECTION_RESULT_ID,
    _jinja,
)
from anonymizer.engine.detection.detection_prompts import (
    _get_augment_prompt,
    _get_latent_prompt,
    _get_validation_prompt,
)
from anonymizer.engine.detection.regex_detection import (
    ResolvedRegexRule,
    resolve_regex_constrained_labels,
    resolve_regex_rules,
    validate_exportable_regex_rules,
)
from anonymizer.engine.detection.repeat_spans import first_labels, repeat_spans
from anonymizer.engine.detection.result import (
    DetectedSpan,
    DetectionFrame,
    DetectorResult,
    DetectorRow,
    _build_entities_by_value,
)
from anonymizer.engine.errors import AnonymizerWorkflowError
from anonymizer.engine.graph_core.stages import run_stages
from anonymizer.engine.ndd.adapter import FailedRecord, NddAdapter
from anonymizer.engine.ndd.backend import raise_if_cancelled
from anonymizer.engine.ndd.model_loader import resolve_model_alias, resolve_model_aliases
from anonymizer.engine.row_partitioning import cell_text, resolve_source_positions, try_resolve_source_positions
from anonymizer.engine.schemas import (
    EntitiesByValueSchema,
    EntitiesSchema,
    LatentEntitiesSchema,
    LatentEntitySchema,
)
from anonymizer.engine.workflow_columns.detection.config import (
    AugmentationConfig,
    ChunkedValidationConfig,
    DetectionTransformConfig,
    DetectionTransformOperation,
    RegexDetectionConfig,
)
from anonymizer.measurement import stage_timer

logger = logging.getLogger("anonymizer.detection")


@dataclass
class _DetectionRows:
    """The frame the detection stages work on, the source rows it came from, and the failures so far."""

    frame: pd.DataFrame
    positions: tuple[int, ...] = ()
    failed: list[FailedRecord] = field(default_factory=list)


class EntityDetectionWorkflow:
    """Detection workflow using NDD LLM and Anonymizer workflow columns."""

    def __init__(self, adapter: NddAdapter) -> None:
        self._adapter = adapter

    def detect_and_validate_entities(
        self,
        dataframe: pd.DataFrame,
        *,
        options: DetectionOptions,
        context: RunContext,
    ) -> DetectionFrame:
        """Run the core detection pipeline: GLiNER NER, LLM validation, LLM augmentation, and finalization.

        This is the primary detection workflow. It detects entities via GLiNER,
        validates/reclassifies them with an LLM (chunked across a pool of
        validator aliases), augments with additional entities the detector may
        have missed, and produces final standoff entity spans with overlap
        resolution.
        """
        workflow_model_configs, columns = self._build_detection_spec(options=options, context=context)
        detection_result = self._adapter.run_workflow(
            dataframe,
            model_configs=workflow_model_configs,
            columns=columns,
            workflow_name="entity-detection",
            preview_num_records=context.preview_num_records,
        )
        detected_df = detection_result.dataframe.copy()
        return DetectionFrame(
            dataframe=detected_df,
            failed_records=detection_result.failed_records,
            source_positions=resolve_source_positions(dataframe, detected_df, detection_result.source_positions),
        )

    def _build_detection_spec(
        self,
        *,
        options: DetectionOptions,
        context: RunContext,
    ) -> tuple[list[ModelConfig], list[ColumnConfigT]]:
        """Build the (model_configs, columns) for the core detection workflow.

        Shared by :meth:`detect_and_validate_entities` (which executes it in-process)
        and :meth:`build_detection_config` (which exports it for an external runtime),
        so both paths run exactly the same workflow.
        """
        scope = _DetectionLabelScope.of(options)
        workflow_model_configs = self._inject_detector_params(
            model_configs=context.model_configs,
            selected_models=context.models.detection,
            labels=scope.model_labels,
            gliner_detection_threshold=options.gliner_threshold,
            label_groups=scope.model_label_groups,
        )
        aliases = _DetectionAliases.of(context.models.detection)
        return workflow_model_configs, _detection_columns(
            options=options, context=context, scope=scope, aliases=aliases
        )

    def build_detection_config(
        self,
        dataframe: pd.DataFrame,
        *,
        seed_path: str | Path,
        options: DetectionOptions,
        context: RunContext,
    ) -> DataDesignerConfigBuilder:
        """Build (without executing) the core detection workflow as a DataDesigner
        config, for an external at-scale executor to run. Produces the same columns
        as :meth:`detect_and_validate_entities` (culminating in final entities); the
        external runtime supplies the model providers and the seed dataset.
        """
        validate_exportable_regex_rules(list(options.regex_rules), active_labels=list(options.ordered_labels))
        workflow_model_configs, columns = self._build_detection_spec(options=options, context=context)
        return self._adapter.build_config(
            dataframe,
            model_configs=workflow_model_configs,
            columns=columns,
            seed_path=seed_path,
        )

    def build_detection_builder_for_seed(
        self,
        *,
        seed_path: str | Path,
        options: DetectionOptions,
        context: RunContext,
        job_index: int = 0,
        num_jobs: int = 1,
    ) -> DataDesignerConfigBuilder:
        """Build the detection workflow reading an EXISTING seed parquet (no write).

        Same columns as :meth:`build_detection_config`, but the seed dataset points at an
        already-written ``seed_path`` and optionally selects this worker's ordered
        partition (``job_index`` of ``num_jobs``). For a distributed executor (e.g. a SLURM
        orchestrator), the plugin column configs remain serializable and the model aliases
        are resolved by the runtime's providers.
        """
        validate_exportable_regex_rules(list(options.regex_rules), active_labels=list(options.ordered_labels))
        workflow_model_configs, columns = self._build_detection_spec(options=options, context=context)
        return self._adapter.build_config_for_seed(
            model_configs=workflow_model_configs,
            columns=columns,
            seed_path=seed_path,
            job_index=job_index,
            num_jobs=num_jobs,
        )

    def identify_latent_entities(
        self,
        dataframe: pd.DataFrame,
        *,
        options: DetectionOptions,
        context: RunContext,
        latent_goal: PrivacyGoal,
    ) -> DetectionFrame:
        """Detect latent/inferred entities that could enable re-identification.

        Runs after ``detect_and_validate_entities`` when rewrite mode is
        enabled. Uses an LLM to identify entities inferable from context.
        """
        excluded = list(options.excluded_labels)
        selected_models = context.models.detection
        workflow_model_configs = self._inject_detector_params(
            model_configs=context.model_configs,
            selected_models=selected_models,
            labels=list(options.ordered_labels),
            gliner_detection_threshold=options.gliner_threshold,
        )
        latent_alias = resolve_model_alias("latent_detector", selected_models)
        latent_result = self._adapter.run_workflow(
            dataframe,
            model_configs=workflow_model_configs,
            columns=[
                LLMStructuredColumnConfig(
                    name=COL_LATENT_ENTITIES,
                    prompt=_get_latent_prompt(
                        data_summary=context.data_summary,
                        privacy_goal=latent_goal,
                        excluded_entity_labels=excluded,
                    ),
                    model_alias=latent_alias,
                    output_format=LatentEntitiesSchema,
                )
            ],
            workflow_name="latent-entity-detection",
            preview_num_records=context.preview_num_records,
        )
        latent_df = latent_result.dataframe.copy()
        if COL_LATENT_ENTITIES in latent_df.columns:
            latent_df[COL_LATENT_ENTITIES] = latent_df[COL_LATENT_ENTITIES].apply(
                lambda raw: _filter_excluded_latent_entities(raw, excluded)
            )
        return DetectionFrame(
            dataframe=latent_df,
            failed_records=latent_result.failed_records,
            source_positions=resolve_source_positions(dataframe, latent_df, latent_result.source_positions),
        )

    def run(
        self,
        dataframe: pd.DataFrame,
        *,
        options: DetectionOptions,
        context: RunContext,
        latent_goal: PrivacyGoal | None = None,
    ) -> DetectorResult:
        """Detect entities in ``dataframe`` (``detect_frame``) and return them as a ``DetectorResult`` for its records
        (``builtin_detector_result``), which every detector returns."""
        detected = self.detect_frame(dataframe, options=options, context=context, latent_goal=latent_goal)
        return builtin_detector_result(dataframe, detected)

    def detect_frame(
        self,
        dataframe: pd.DataFrame,
        *,
        options: DetectionOptions,
        context: RunContext,
        latent_goal: PrivacyGoal | None = None,
    ) -> DetectionFrame:
        """Run the full detection pipeline, optionally including latent entity detection, and return its frame.

        Calls ``detect_and_validate_entities`` first, then ``identify_latent_entities`` when
        ``latent_goal`` is set (rewrite mode). Merges failures from both stages.
        """
        with stage_timer(
            "EntityDetectionWorkflow.run",
            input_row_count=len(dataframe),
            tag_latent_entities=latent_goal is not None,
        ) as measurement:
            allowed = set(options.ordered_labels) if options.strict_labels else None
            excluded = set(options.excluded_labels) or None
            rows = _DetectionRows(dataframe)

            def detect() -> None:
                detected_result = self.detect_and_validate_entities(dataframe, options=options, context=context)
                rows.frame = detected_result.dataframe
                # The older two-argument result reports no positions; unique record IDs can still resolve them.
                rows.positions = detected_result.source_positions or (
                    try_resolve_source_positions(dataframe, detected_result.dataframe, None) or ()
                )
                rows.failed = detected_result.failed_records

            def tag_latent() -> None:
                if latent_goal is None:  # the stage is only added when it is set; this narrows the type
                    return
                latent_result = self.identify_latent_entities(
                    rows.frame, options=options, context=context, latent_goal=latent_goal
                )
                rows.frame = latent_result.dataframe
                # Positions the first stage could not resolve stay unreported; the caller falls back to record IDs.
                rows.positions = rows.positions and tuple(
                    rows.positions[position] for position in latent_result.source_positions
                )
                rows.failed = [*rows.failed, *latent_result.failed_records]

            def finalize() -> None:
                final_df = rows.frame.copy()
                # When entity_labels is explicitly provided (even if it matches DEFAULT_ENTITY_LABELS),
                # the augmenter is strict and out-of-scope labels are filtered.
                # entity_labels=None is the only way to get permissive augmentation.
                if COL_DETECTED_ENTITIES in final_df.columns:
                    final_df[COL_FINAL_ENTITIES] = final_df[COL_DETECTED_ENTITIES].apply(
                        lambda raw: _materialize_final_entities(
                            raw,
                            allowed_labels=allowed,
                            excluded_entity_labels=excluded,
                        )
                    )
                    final_df[COL_ENTITIES_BY_VALUE] = final_df[COL_FINAL_ENTITIES].apply(_build_entities_by_value)
                rows.frame = final_df

            raise_if_cancelled(
                run_stages(
                    "detection",
                    [
                        ("detect", detect),
                        *([("tag-latent", tag_latent)] if latent_goal is not None else []),
                        ("finalize", finalize),
                    ],
                )
            )
            result = DetectionFrame(
                dataframe=rows.frame,
                failed_records=rows.failed,
                source_positions=rows.positions,
            )
            measurement.update(
                output_row_count=len(result.dataframe),
                failed_record_count=len(result.failed_records),
            )
            return result

    def _inject_detector_params(
        self,
        *,
        model_configs: Sequence[ModelConfig],
        selected_models: DetectionModelSelection,
        labels: list[str],
        gliner_detection_threshold: float,
        label_groups: Sequence[tuple[str, Sequence[str]]] = (),
    ) -> list[ModelConfig]:
        """Copy ``model_configs`` with the detector's labels and threshold set.

        With ``label_groups`` (split detection), each group also gets a copy of the detector config under
        ``group_detector_alias(detector, group)`` carrying only that group's labels: GLiNER reads its labels from
        the alias's ``extra_body``, so one alias can serve only one label list.
        """
        resolved = deepcopy(list(model_configs))
        for config in resolved:
            if config.alias != selected_models.entity_detector:
                continue
            _set_detector_params(config, labels=labels, threshold=gliner_detection_threshold)
            for group, group_labels in label_groups:
                clone = config.model_copy(deep=True, update={"alias": group_detector_alias(config.alias, group)})
                _set_detector_params(clone, labels=list(group_labels), threshold=gliner_detection_threshold)
                resolved.append(clone)
            break
        return resolved


def _set_detector_params(config: ModelConfig, *, labels: list[str], threshold: float) -> None:
    if config.inference_parameters.extra_body is None:
        config.inference_parameters.extra_body = {}
    config.inference_parameters.extra_body["labels"] = labels
    config.inference_parameters.extra_body["threshold"] = threshold
    config.inference_parameters.extra_body["flat_ner"] = False


def group_detector_alias(detector_alias: str, group: str) -> str:
    """The model alias of one label group's detector calls under split detection."""
    return f"{detector_alias}__{group}"


def group_raw_detected_column(group: str) -> str:
    """The column holding one label group's raw detector output under split detection."""
    return f"{COL_RAW_DETECTED_GROUP_PREFIX}{group}"


@dataclass(frozen=True)
class _DetectionLabelScope:
    """The labels one detection call works with, and the regex rules that serve them."""

    labels: list[str]
    allowed: list[str] | None
    excluded: list[str]
    model_labels: list[str]
    """The labels the detector and augmenter look for: those no regex rule constrains."""
    regex_constrained_labels: set[str]
    regex_rules: list[ResolvedRegexRule]
    model_label_groups: tuple[tuple[str, tuple[str, ...]], ...] = ()
    """Split detection's groups, each holding only its model labels; groups left empty are dropped. Empty when
    split detection is off."""

    @classmethod
    def of(cls, options: DetectionOptions) -> _DetectionLabelScope:
        labels = list(options.ordered_labels)
        custom_rules = list(options.regex_rules)
        regex_constrained_labels = resolve_regex_constrained_labels(
            labels=labels,
            builtin_regexes=options.builtin_regexes,
            rules=custom_rules,
        )
        normalized_regex_constrained_labels = label_keys(regex_constrained_labels)
        model_label_groups = tuple(
            (name, kept)
            for name, group_labels in options.label_groups or ()
            if (
                kept := tuple(
                    label
                    for label in group_labels
                    if in_label_scope(label, excluded=normalized_regex_constrained_labels)
                )
            )
        )
        return cls(
            labels=labels,
            allowed=labels if options.strict_labels else None,
            excluded=list(options.excluded_labels),
            model_labels=[
                label for label in labels if in_label_scope(label, excluded=normalized_regex_constrained_labels)
            ],
            regex_constrained_labels=regex_constrained_labels,
            regex_rules=resolve_regex_rules(
                labels=labels,
                builtin_regexes=options.builtin_regexes,
                rules=custom_rules,
            ),
            model_label_groups=model_label_groups,
        )


@dataclass(frozen=True)
class _DetectionAliases:
    detector: str
    validators: Sequence[str]
    augmenter: str

    @classmethod
    def of(cls, selected_models: DetectionModelSelection) -> _DetectionAliases:
        validator_aliases = resolve_model_aliases("entity_validator", selected_models)
        logger.debug(
            "detection models configured: validator_pool_size=%d",
            len(validator_aliases),
        )
        # ModelConfig.max_parallel_requests caps concurrency *per alias*. When
        # the pool has multiple validators each gets its own cap, so total
        # in-flight validator calls can reach sum(per-alias caps). Operators
        # provisioning rate budgets for downstream providers should size each
        # alias's cap accordingly.
        if len(validator_aliases) > 1:
            logger.warning(
                "entity validation runs across a pool of %d aliases. "
                "max_parallel_requests is enforced per alias, so the pool "
                "multiplies total in-flight validator calls; budget provider "
                "TPM/RPM accordingly.",
                len(validator_aliases),
            )
        return cls(
            detector=resolve_model_alias("entity_detector", selected_models),
            validators=validator_aliases,
            augmenter=resolve_model_alias("entity_augmenter", selected_models),
        )


def _detection_columns(
    *,
    options: DetectionOptions,
    context: RunContext,
    scope: _DetectionLabelScope,
    aliases: _DetectionAliases,
) -> list[ColumnConfigT]:
    """The core detection workflow's columns: regex, detector, validation, augmentation and finalization."""
    return cast(
        list[ColumnConfigT],
        [
            RegexDetectionConfig(
                name=COL_REGEX_ENTITIES,
                rules=scope.regex_rules,
                timeout_seconds=options.regex_limits.min_timeout_seconds,
                timeout_seconds_per_million_characters=options.regex_limits.timeout_seconds_per_million_characters,
                max_matches_per_rule=options.regex_limits.max_matches_per_rule,
            ),
            DetectionTransformConfig(
                name=COL_DETECTOR_SOURCE,
                operation=DetectionTransformOperation.PREPARE_DETECTOR_SOURCE,
                drop=True,
            ),
            *_detector_columns(scope=scope, detector_alias=aliases.detector),
            DetectionTransformConfig(
                name=COL_SEED_ENTITIES,
                operation=DetectionTransformOperation.PARSE_DETECTED_ENTITIES,
                detection_result_id=SEED_DETECTION_RESULT_ID,
                source_instance=aliases.detector,
                regex_constrained_entity_labels=sorted(scope.regex_constrained_labels),
                propagate_skip=False,
            ),
            DetectionTransformConfig(
                name=COL_SEED_VALIDATION_CANDIDATES,
                operation=DetectionTransformOperation.PREPARE_VALIDATION_INPUTS,
            ),
            ChunkedValidationConfig(
                name=COL_VALIDATION_DECISIONS,
                pool=list(aliases.validators),
                max_entities_per_call=options.validation_max_entities_per_call,
                excerpt_window_chars=options.validation_excerpt_window_chars,
                allowed_entity_labels=scope.allowed,
                excluded_entity_labels=scope.excluded,
                prompt_template=_get_validation_prompt(
                    data_summary=context.data_summary,
                    labels=scope.labels,
                    examples_by_label=options.validator_examples,
                    configured_examples=options.augmenter_examples,
                    excluded_entity_labels=scope.excluded,
                ),
                drop=True,
            ),
            DetectionTransformConfig(
                name=COL_ADMISSION_RESULTS,
                operation=DetectionTransformOperation.ADMIT_VALIDATION_DECISIONS,
                allowed_entity_labels=scope.allowed,
                excluded_entity_labels=scope.excluded,
                regex_constrained_entity_labels=sorted(scope.regex_constrained_labels),
            ),
            DetectionTransformConfig(
                name=COL_SEED_ENTITIES_JSON,
                operation=DetectionTransformOperation.APPLY_VALIDATION_TO_SEED_ENTITIES,
            ),
            AugmentationConfig(
                name=COL_AUGMENTED_ENTITIES,
                prompt_template=_get_augment_prompt(
                    data_summary=context.data_summary,
                    labels=scope.model_labels,
                    strict_labels=options.strict_labels,
                    configured_examples=options.augmenter_examples,
                    excluded_entity_labels=scope.excluded,
                ),
                model_alias=aliases.augmenter,
                allowed_entity_labels=scope.allowed,
                excluded_entity_labels=scope.excluded,
                enabled=bool(scope.model_labels),
                regex_constrained_entity_labels=sorted(scope.regex_constrained_labels),
            ),
            DetectionTransformConfig(
                name=COL_MERGED_ENTITIES,
                operation=DetectionTransformOperation.MERGE_AND_BUILD_CANDIDATES,
            ),
            DetectionTransformConfig(
                name=COL_DETECTED_ENTITIES,
                operation=DetectionTransformOperation.FINALIZE_ENTITIES,
            ),
        ],
    )


def _detector_columns(*, scope: _DetectionLabelScope, detector_alias: str) -> list[ColumnConfigT]:
    """The columns that fill ``COL_RAW_DETECTED``: one detector call, or one per label group and their fan-in.

    Under split detection every group's candidates are combined before validation, so the validator runs once per
    record on the union, exactly as for one detector call.
    """
    if not scope.model_label_groups:
        return [
            LLMTextColumnConfig(
                name=COL_RAW_DETECTED,
                prompt=_jinja(COL_DETECTOR_SOURCE, key="text"),
                model_alias=detector_alias,
                skip=SkipConfig(when=f"{{{{ {COL_DETECTOR_SOURCE} == {COL_DETECTOR_SOURCE} }}}}", value="")
                if not scope.model_labels
                else None,
            )
        ]
    group_columns = [group_raw_detected_column(name) for name, _ in scope.model_label_groups]
    return cast(
        list[ColumnConfigT],
        [
            *(
                LLMTextColumnConfig(
                    name=column,
                    prompt=_jinja(COL_DETECTOR_SOURCE, key="text"),
                    model_alias=group_detector_alias(detector_alias, name),
                )
                for column, (name, _) in zip(group_columns, scope.model_label_groups)
            ),
            DetectionTransformConfig(
                name=COL_RAW_DETECTED,
                operation=DetectionTransformOperation.COMBINE_GROUP_DETECTIONS,
                group_raw_columns=group_columns,
            ),
        ],
    )


def _materialize_final_entities(
    raw: object,
    *,
    allowed_labels: set[str] | None,
    excluded_entity_labels: set[str] | None = None,
) -> dict:
    """Build COL_FINAL_ENTITIES, applying the configured label scope."""
    parsed = EntitiesSchema.from_raw(raw)
    allowed = label_keys(allowed_labels) if allowed_labels is not None else None
    excluded = label_keys(excluded_entity_labels)
    kept = [e for e in parsed.entities if in_label_scope(e.label, excluded=excluded, allowed=allowed)]
    return EntitiesSchema(entities=kept).model_dump()


def _filter_excluded_latent_entities(raw: object, excluded_entity_labels: list[str] | None) -> object:
    """Remove excluded latent labels while preserving the structured payload shape."""
    excluded = label_keys(excluded_entity_labels)
    if not excluded:
        return raw

    if isinstance(raw, LatentEntitiesSchema):
        kept = [entity for entity in raw.latent_entities if in_label_scope(entity.label, excluded=excluded)]
        return LatentEntitiesSchema(latent_entities=kept).model_dump(mode="json")

    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return raw
        return _filter_excluded_latent_entities(parsed, excluded_entity_labels)

    if isinstance(raw, dict):
        entities = raw.get("latent_entities")
        if not isinstance(entities, list):
            return raw
        return {
            **raw,
            "latent_entities": [
                entity
                for entity in entities
                if not isinstance(entity, dict) or in_label_scope(str(entity.get("label", "")), excluded=excluded)
            ],
        }

    # Retain support for legacy list-shaped traces.
    if isinstance(raw, list):
        return [
            entity
            for entity in raw
            if not isinstance(entity, dict) or in_label_scope(str(entity.get("label", "")), excluded=excluded)
        ]

    return raw


def builtin_detector_result(source: pd.DataFrame, result: DetectionFrame) -> DetectorResult:
    """The built-in detector's frame ``result`` as a ``DetectorResult`` for ``source``'s records.

    Each returned row is placed at its input position and named by that record's id. Its spans are its final
    entities plus a span at each missed repeat (``_builtin_row``), its extra values the by-value pairs no span
    reports, and its latent entries its latent entities. The
    frame itself is kept, with the record id column, for its diagnostic columns. A frame that cannot be placed is a
    wiring fault and raises ``AnonymizerWorkflowError``, as does a frame whose record ids disagree with its positions.
    """
    positions = resolve_source_positions(source, result.dataframe, result.source_positions or None)
    ids = [str(i) for i in source[RECORD_ID_COLUMN]]
    record_ids = [ids[position] for position in positions]
    carried = result.dataframe.get(RECORD_ID_COLUMN)
    if carried is not None and [str(i) for i in carried] != record_ids:
        raise AnonymizerWorkflowError("The detection result's record ids disagree with the rows it is placed at")
    frame = result.dataframe.reset_index(drop=True).assign(**{RECORD_ID_COLUMN: record_ids})
    texts = [cell_text(source[COL_TEXT].iloc[position]) for position in positions] if COL_TEXT in source else []
    rows = tuple(
        _builtin_row(record_id, cells, texts[row] if texts else "")
        for row, (record_id, (_, cells)) in enumerate(zip(record_ids, frame.iterrows()))
    )
    built = DetectorResult(rows=rows, failed=tuple(result.failed_records))
    object.__setattr__(built, "_diagnostics", frame)  # private and not a constructor argument
    return built


def _builtin_row(record_id: str, cells: pd.Series, text: str) -> DetectorRow:
    """One returned row as a ``DetectorRow``, with a span (``source="repeat"``) at each missed repeat of a value it
    reports, in Replace and Rewrite alike (``repeat_spans``)."""
    entities = EntitiesSchema.from_raw(cells.get(COL_FINAL_ENTITIES)).entities
    listed = cells.get(COL_ENTITIES_BY_VALUE)
    pairs = [
        (item.value, list(item.labels))
        for item in (EntitiesByValueSchema.from_raw(listed).entities_by_value if _present(listed) else [])
        if item.value
    ]
    values = [e.value for e in entities] + [value for value, _ in pairs]
    added = repeat_spans(text, EntitiesSchema(entities=entities), values, first_labels(entities, pairs))
    spans = tuple(
        DetectedSpan(
            start=e.start_position, end=e.end_position, label=e.label, value=e.value, score=e.score, source=e.source
        )
        for e in [*entities, *added]
    )
    spanned = {(s.value, s.label) for s in spans}
    extra = tuple(
        (value, label) for value, labels in pairs for label in labels if label and (value, label) not in spanned
    )
    latent_cell = cells.get(COL_LATENT_ENTITIES)
    latent = tuple(_latent_entities(latent_cell)) if _present(latent_cell) else ()
    return DetectorRow(record_id=record_id, spans=spans, extra_values=extra, latent=latent)


def _latent_entities(cell: object) -> list[LatentEntitySchema]:
    if isinstance(cell, LatentEntitiesSchema):
        return cell.latent_entities
    payload = json.loads(cell) if isinstance(cell, str) else cell
    return LatentEntitiesSchema.model_validate(payload).latent_entities


def _present(cell: object) -> bool:
    return cell is not None and not (isinstance(cell, float) and cell != cell)
