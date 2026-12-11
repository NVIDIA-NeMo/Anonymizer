# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable
from functools import cached_property
from typing import Any

from data_designer.config.column_configs import GenerationStrategy
from data_designer.engine.column_generators.generators.base import (
    ColumnGeneratorCellByCell,
    ColumnGeneratorWithModelRegistry,
)

from anonymizer.engine.constants import (
    COL_REGEX_ACCEPTED_ENTITIES,
    COL_REGEX_DETECTION_RESULTS,
    COL_REGEX_ENTITIES,
    COL_REGEX_VALIDATION_TRACE,
    COL_TEXT,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.augmentation import (
    _ResponseFormatSwitch,
    augment_row_async,
    build_response_format_switch,
    reply_char_limit,
)
from anonymizer.engine.detection.custom_columns import (
    admit_validation_decisions,
    apply_validation_to_seed_entities,
    finalize_entities,
    merge_and_build_candidates,
    parse_detected_entities,
    prepare_detector_source,
    prepare_validation_inputs,
)
from anonymizer.engine.detection.decision.client import SystemOneClient, resolve_api_key, system_one_url
from anonymizer.engine.detection.decision.validation import DecisionValidationParams, decision_validate_row_async
from anonymizer.engine.detection.regex_detection import (
    build_regex_detection_results,
    calculate_regex_timeout,
    detect_regex_entities,
)
from anonymizer.engine.ndd.adapter import effective_max_tokens
from anonymizer.engine.schemas import EntitiesSchema, SourceTextRef
from anonymizer.engine.workflow_columns.detection.config import (
    AugmentationConfig,
    DecisionValidationConfig,
    DetectionTransformConfig,
    DetectionTransformOperation,
    RegexDetectionConfig,
)

_TRANSFORMS: dict[DetectionTransformOperation, Callable[[dict[str, Any]], dict[str, Any]]] = {
    DetectionTransformOperation.PREPARE_DETECTOR_SOURCE: prepare_detector_source,
    DetectionTransformOperation.PREPARE_VALIDATION_INPUTS: prepare_validation_inputs,
    DetectionTransformOperation.APPLY_VALIDATION_TO_SEED_ENTITIES: apply_validation_to_seed_entities,
    DetectionTransformOperation.MERGE_AND_BUILD_CANDIDATES: merge_and_build_candidates,
    DetectionTransformOperation.FINALIZE_ENTITIES: finalize_entities,
}


class DetectionTransformGenerator(ColumnGeneratorCellByCell[DetectionTransformConfig]):
    def generate(self, data: dict[str, Any]) -> dict[str, Any]:
        operation = DetectionTransformOperation(self.config.operation)
        if operation == DetectionTransformOperation.PARSE_DETECTED_ENTITIES:
            return parse_detected_entities(
                data,
                detection_result_id=self.config.detection_result_id,
                source_instance=self.config.source_instance,
                regex_constrained_entity_labels=self.config.regex_constrained_entity_labels,
            )
        if operation == DetectionTransformOperation.ADMIT_VALIDATION_DECISIONS:
            return admit_validation_decisions(
                data,
                allowed_entity_labels=self.config.allowed_entity_labels,
                excluded_entity_labels=self.config.excluded_entity_labels,
                regex_constrained_entity_labels=self.config.regex_constrained_entity_labels,
            )
        return _TRANSFORMS[operation](data)


class DecisionValidationGenerator(ColumnGeneratorWithModelRegistry[DecisionValidationConfig]):
    """Judge every candidate of a row with the configured decision model."""

    @staticmethod
    def get_generation_strategy() -> GenerationStrategy:
        return GenerationStrategy.CELL_BY_CELL

    @cached_property
    def _client(self) -> SystemOneClient:
        """One client per generator, so its request cap applies across every row it serves."""
        alias = self.config.model_alias
        model_config = self.get_model_config(alias)
        provider = self.model_registry.get_model_provider(model_alias=alias)
        return SystemOneClient(
            url=system_one_url(provider.endpoint),
            model=model_config.model,
            api_key=resolve_api_key(provider.api_key),
            max_parallel_requests=model_config.inference_parameters.max_parallel_requests,
            timeout=float(model_config.inference_parameters.timeout or 120),
            extra_headers=dict(provider.extra_headers or {}),
        )

    @cached_property
    def _params(self) -> DecisionValidationParams:
        return DecisionValidationParams(
            profile=self.config.profile,
            labels=list(self.config.labels),
            label_examples=dict(self.config.label_examples),
            allowed_entity_labels=self.config.allowed_entity_labels,
            excluded_entity_labels=list(self.config.excluded_entity_labels),
        )

    def generate(self, data: dict[str, Any]) -> dict[str, Any]:  # ty: ignore[invalid-method-override]
        raise NotImplementedError("DecisionValidationGenerator is async-only; use agenerate().")

    async def agenerate(self, data: dict[str, Any]) -> dict[str, Any]:  # ty: ignore[invalid-method-override]
        return await decision_validate_row_async(data, self._params, self._client)


class AugmentationGenerator(ColumnGeneratorWithModelRegistry[AugmentationConfig]):
    """Generate and ground augmenter output before publishing the column."""

    @staticmethod
    def get_generation_strategy() -> GenerationStrategy:
        return GenerationStrategy.CELL_BY_CELL

    def generate(self, data: dict[str, Any]) -> dict[str, Any]:  # ty: ignore[invalid-method-override]
        raise NotImplementedError("AugmentationGenerator is async-only; use agenerate().")

    @cached_property
    def _response_format(self) -> _ResponseFormatSwitch:
        """Built on first use and kept for this generator's DataDesigner call."""
        alias = self.config.model_alias
        provider = self.model_registry.get_model_provider(model_alias=alias)
        return build_response_format_switch(
            provider_type=provider.provider_type,
            extra_bodies=(self.get_model_config(alias).inference_parameters.extra_body, provider.extra_body),
        )

    @cached_property
    def _max_reply_chars(self) -> int:
        alias = self.config.model_alias
        provider = self.model_registry.get_model_provider(model_alias=alias)
        return reply_char_limit(effective_max_tokens(self.get_model_config(alias), provider.extra_body))

    async def agenerate(self, data: dict[str, Any]) -> dict[str, Any]:  # ty: ignore[invalid-method-override]
        return await augment_row_async(
            row=data,
            prompt_template=self.config.prompt_template,
            model_alias=self.config.model_alias,
            facade=self.get_model(self.config.model_alias),
            system_prompt=self.config.system_prompt,
            max_conversation_restarts=self.resource_provider.run_config.max_conversation_restarts,
            max_correction_steps=self.resource_provider.run_config.max_conversation_correction_steps,
            enabled=self.config.enabled,
            response_format=self._response_format if self.config.enabled else None,
            max_reply_chars=self._max_reply_chars if self.config.enabled else reply_char_limit(None),
        )


class RegexDetectionGenerator(ColumnGeneratorCellByCell[RegexDetectionConfig]):
    """Run bounded local recognition and publish source-bound observations."""

    def generate(self, data: dict[str, Any]) -> dict[str, Any]:
        text = str(data[COL_TEXT])
        result = detect_regex_entities(
            text,
            rules=self.config.rules,
            timeout_seconds=calculate_regex_timeout(
                len(text),
                min_timeout_seconds=self.config.timeout_seconds,
                timeout_seconds_per_million_characters=self.config.timeout_seconds_per_million_characters,
            ),
            max_matches_per_rule=self.config.max_matches_per_rule,
        )
        data[COL_REGEX_ENTITIES] = EntitiesSchema(
            entities=[entity.as_dict() for entity in result.llm_entities]
        ).model_dump(mode="json")
        data[COL_REGEX_ACCEPTED_ENTITIES] = EntitiesSchema(
            entities=[entity.as_dict() for entity in result.accepted_entities]
        ).model_dump(mode="json")
        data[COL_REGEX_VALIDATION_TRACE] = [entry.as_dict() for entry in result.validation_trace]
        data[COL_REGEX_DETECTION_RESULTS] = [
            item.model_dump(mode="json")
            for item in build_regex_detection_results(
                text=text,
                source_text_ref=SourceTextRef(record_id=str(data[RECORD_ID_COLUMN]), field_id=COL_TEXT),
                matches=result,
            )
        ]
        return data
