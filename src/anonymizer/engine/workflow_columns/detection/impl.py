# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from collections.abc import Callable
from functools import cached_property
from typing import Any, TypeVar

from data_designer.config.column_configs import GenerationStrategy
from data_designer.config.scheduling import SchedulingMetadata
from data_designer.engine.column_generators.generators.base import (
    ColumnGeneratorCellByCell,
    ColumnGeneratorWithModelRegistry,
)
from data_designer.engine.models.recipes.response_recipes import TextResponseRecipe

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
from anonymizer.engine.detection.backend import _coerce_int
from anonymizer.engine.detection.caller_validation import caller_validate_row, resolve_caller_validator
from anonymizer.engine.detection.chunked_validation import (
    ChunkedValidationParams,
    chunked_validate_row_async,
)
from anonymizer.engine.detection.custom_columns import (
    admit_validation_decisions,
    apply_validation_to_seed_entities,
    combine_detector_outputs,
    finalize_entities,
    merge_and_build_candidates,
    parse_detected_entities,
    prepare_detector_source,
    prepare_validation_inputs,
)
from anonymizer.engine.detection.detector_reply import DETECTOR_REPLY_RETRIES
from anonymizer.engine.detection.regex_detection import (
    build_regex_detection_results,
    calculate_regex_timeout,
    detect_regex_entities,
)
from anonymizer.engine.detection.view_calls import ViewReplyError, call_per_view, plan_reads, view_trace
from anonymizer.engine.detection.views import (
    ViewRange,
    merge_view_entities,
    parse_raw_entities,
    shift_view_entities,
)
from anonymizer.engine.ndd.adapter import configured_max_tokens
from anonymizer.engine.schemas import EntitiesSchema, SourceTextRef
from anonymizer.engine.workflow_columns.detection.config import (
    AugmentationConfig,
    CallerValidationConfig,
    ChunkedValidationConfig,
    DetectionTransformConfig,
    DetectionTransformOperation,
    RegexDetectionConfig,
    ViewDetectionConfig,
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
        if operation == DetectionTransformOperation.COMBINE_DETECTOR_OUTPUTS:
            return combine_detector_outputs(
                data,
                detector_raw_columns=self.config.detector_raw_columns,
                allowed_entity_labels=self.config.allowed_entity_labels,
                excluded_entity_labels=self.config.excluded_entity_labels,
            )
        if operation == DetectionTransformOperation.PARSE_DETECTED_ENTITIES:
            return parse_detected_entities(
                data,
                detection_result_id=self.config.detection_result_id,
                source_instance=self.config.source_instance,
                reads_columns=self.config.reads_columns,
                detector_skipped=self.config.detector_skipped,
                regex_constrained_entity_labels=self.config.regex_constrained_entity_labels,
            )
        if operation == DetectionTransformOperation.ADMIT_VALIDATION_DECISIONS:
            return admit_validation_decisions(
                data,
                allowed_entity_labels=self.config.allowed_entity_labels,
                excluded_entity_labels=self.config.excluded_entity_labels,
                regex_constrained_entity_labels=self.config.regex_constrained_entity_labels,
                augmenter_protected_labels=self.config.augmenter_protected_labels,
            )
        return _TRANSFORMS[operation](data)


_ModelColumn = TypeVar("_ModelColumn", ViewDetectionConfig, AugmentationConfig, ChunkedValidationConfig)


class _OptionalModelGenerator(ColumnGeneratorWithModelRegistry[_ModelColumn]):
    """A statically disabled stage has no model endpoint for the scheduler."""

    def get_scheduling_metadata(self) -> SchedulingMetadata:
        return super().get_scheduling_metadata() if self.config.enabled else SchedulingMetadata.local()


class ViewDetectionGenerator(_OptionalModelGenerator[ViewDetectionConfig]):
    """Call the detector once per view of the Record text and publish one raw reply at Record offsets.

    A Record at or under the view size is one view, sent and published exactly as the plain detector column does.
    A longer Record's replies are parsed, shifted to Record offsets, filtered at cut edges and merged into one reply.
    At every length, a reply in the wrong shape is asked again once and fails the Record if it is wrong again;
    a model or provider error is never retried here and reaches the scheduler unchanged, as for one call.
    """

    _RECIPE = TextResponseRecipe()

    @staticmethod
    def get_generation_strategy() -> GenerationStrategy:
        return GenerationStrategy.CELL_BY_CELL

    def generate(self, data: dict[str, Any]) -> dict[str, Any]:  # ty: ignore[invalid-method-override]
        raise NotImplementedError("ViewDetectionGenerator is async-only; use agenerate().")

    def _request(self, prompt: str) -> dict[str, Any]:
        run_config = self.resource_provider.run_config
        return dict(
            prompt=self._RECIPE.apply_recipe_to_user_prompt(prompt),
            parser=self._RECIPE.parse,
            max_correction_steps=run_config.max_conversation_correction_steps,
            max_conversation_restarts=run_config.max_conversation_restarts,
            purpose=f"running generation for column '{self.config.name}'",
        )

    async def agenerate(self, data: dict[str, Any]) -> dict[str, Any]:  # ty: ignore[invalid-method-override]
        if not self.config.enabled:
            data[self.config.name] = ""
            return data
        text = str(data[COL_TEXT])
        if not text:
            # As the plain detector column: an empty prompt fails the Record.
            raise ValueError(f"{self.config.name}: the Record text is empty")
        facade = self.get_model(self.config.model_alias)
        reads = plan_reads(text, self.config.view_chars, facade, self._request)
        views = list(reads)
        max_parallel = max(1, int(getattr(facade, "max_parallel_requests", 1) or 1))

        async def one(view: ViewRange) -> tuple[str, list[dict[str, Any]]]:
            output, _trace = await reads[view].send(facade)
            reply = self._RECIPE.serialize_output(output)
            try:
                raw = parse_raw_entities(reply)
                if len(views) == 1:
                    return reply, raw
                shifted, _dropped = shift_view_entities(
                    view, (_with_int_offsets(entity) for entity in raw), text_length=len(text)
                )
            except ValueError as exc:
                raise ViewReplyError(type(exc).__name__) from None
            return reply, shifted

        outcomes = await call_per_view(
            views, one, step=self.config.name, max_parallel=max_parallel, retries=DETECTOR_REPLY_RETRIES
        )
        support: list[list[int]] = []
        if len(views) == 1:
            reply, raw = outcomes[0].value
            support.append(list(range(len(raw))))
        else:
            merged, _duplicates = merge_view_entities(
                [outcome.value[1] for outcome in outcomes], text=text, support=support
            )
            reply = json.dumps({"entities": merged}, ensure_ascii=False)
        data[self.config.name] = reply
        data[self.config.reads_column] = view_trace(views, outcomes, support)
        data[self.config.attempts_column] = [outcome.attempts for outcome in outcomes]
        return data


def _with_int_offsets(entity: dict[str, Any]) -> dict[str, Any]:
    """The entity with ``start`` and ``end`` read as the plain detector path reads them (an integral float or a
    numeric string becomes an int)."""
    return {**entity, "start": _coerce_int(entity.get("start")), "end": _coerce_int(entity.get("end"))}


class ChunkedValidationGenerator(_OptionalModelGenerator[ChunkedValidationConfig]):
    @staticmethod
    def get_generation_strategy() -> GenerationStrategy:
        return GenerationStrategy.CELL_BY_CELL

    def _params(self, models: dict[str, Any]) -> ChunkedValidationParams:
        return ChunkedValidationParams(
            pool=list(self.config.pool),
            max_entities_per_call=self.config.max_entities_per_call,
            excerpt_window_chars=self.config.excerpt_window_chars,
            max_parallel_chunks=self.config.max_parallel_chunks or _derive_max_parallel_chunks(models),
            max_conversation_restarts=self.resource_provider.run_config.max_conversation_restarts,
            max_correction_steps=self.resource_provider.run_config.max_conversation_correction_steps,
            single_chunk_full_text=self.config.single_chunk_full_text,
            prompt_template=self.config.prompt_template,
            system_prompt=self.config.system_prompt,
            allowed_entity_labels=self.config.allowed_entity_labels,
            excluded_entity_labels=self.config.excluded_entity_labels,
        )

    def generate(self, data: dict[str, Any]) -> dict[str, Any]:  # ty: ignore[invalid-method-override]
        raise NotImplementedError("ChunkedValidationGenerator is async-only; use agenerate().")

    async def agenerate(self, data: dict[str, Any]) -> dict[str, Any]:  # ty: ignore[invalid-method-override]
        models = {alias: self.get_model(alias) for alias in self.config.get_model_aliases()}
        return await chunked_validate_row_async(data, self._params(models), models if self.config.enabled else None)


class CallerValidationGenerator(ColumnGeneratorCellByCell[CallerValidationConfig]):
    """Run a caller's EntityValidator once per row with candidates. Sync, so the validator must be thread-safe."""

    def generate(self, data: dict[str, Any]) -> dict[str, Any]:
        return caller_validate_row(
            data,
            validator=resolve_caller_validator(self.config.validator_id),
            allowed_entity_labels=self.config.allowed_entity_labels,
            excluded_entity_labels=self.config.excluded_entity_labels,
        )


class AugmentationGenerator(_OptionalModelGenerator[AugmentationConfig]):
    """Generate and ground augmenter output before publishing the column, once per view of a long Record."""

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
        return reply_char_limit(configured_max_tokens(self.get_model_config(alias), provider))

    async def agenerate(self, data: dict[str, Any]) -> dict[str, Any]:  # ty: ignore[invalid-method-override]
        return await augment_row_async(
            row=data,
            prompt_template=self.config.prompt_template,
            model_alias=self.config.model_alias,
            facade=self.get_model(self.config.model_alias) if self.config.enabled else None,
            allowed_entity_labels=self.config.allowed_entity_labels,
            excluded_entity_labels=self.config.excluded_entity_labels,
            system_prompt=self.config.system_prompt,
            max_conversation_restarts=self.resource_provider.run_config.max_conversation_restarts,
            max_correction_steps=self.resource_provider.run_config.max_conversation_correction_steps,
            enabled=self.config.enabled,
            regex_constrained_entity_labels=self.config.regex_constrained_entity_labels,
            configured_entity_labels=self.config.configured_entity_labels,
            response_format=self._response_format if self.config.enabled else None,
            max_reply_chars=self._max_reply_chars if self.config.enabled else reply_char_limit(None),
            view_chars=self.config.view_chars,
            step=self.config.name,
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


def _derive_max_parallel_chunks(models: dict[str, Any]) -> int:
    return max(1, sum(max(1, int(getattr(model, "max_parallel_requests", 1) or 1)) for model in models.values()))
