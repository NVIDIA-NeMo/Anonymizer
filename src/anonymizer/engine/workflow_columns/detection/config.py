# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from enum import StrEnum, auto
from typing import ClassVar, Literal

from data_designer.config.base import SingleColumnConfig
from pydantic import Field

from anonymizer.config.regex import DEFAULT_REGEX_TIMEOUT_SECONDS_PER_MILLION_CHARACTERS
from anonymizer.engine.constants import (
    COL_ADMISSION_RESULTS,
    COL_ADMITTED_CANDIDATES,
    COL_AUGMENTATION_ADMISSION_RESULTS,
    COL_AUGMENTATION_ATTEMPTS,
    COL_AUGMENTATION_DETECTION_RESULT,
    COL_AUGMENTATION_RESPONSE_FORMAT,
    COL_AUGMENTED_CANDIDATES,
    COL_DETECTOR_ORIGINS,
    COL_INITIAL_TAGGED_TEXT,
    COL_RAW_DETECTED,
    COL_RECONCILED_CANDIDATES,
    COL_REGEX_ACCEPTED_ENTITIES,
    COL_REGEX_DETECTION_RESULTS,
    COL_REGEX_VALIDATION_TRACE,
    COL_SEED_DETECTION_RESULT,
    COL_SEED_ENTITIES,
    COL_SEED_ENTITIES_JSON,
    COL_TAG_NOTATION,
    COL_TAGGED_TEXT,
    COL_TEXT,
    COL_VALIDATION_CANDIDATES,
    COL_VALIDATION_DECISIONS,
    COL_VALIDATION_INVENTORIES,
    RECORD_ID_COLUMN,
    SEED_DETECTION_RESULT_ID,
)
from anonymizer.engine.detection.regex_detection import ResolvedRegexRule


class ViewDetectionConfig(SingleColumnConfig):
    """The detector called once per view of the Record text, inside one cell; publishes one raw reply.

    A Record at or under ``view_chars`` is one view and its reply is published unchanged.
    """

    column_type: Literal["anonymizer-view-detection"] = "anonymizer-view-detection"  # ty: ignore[invalid-mutable-override]
    model_alias: str = Field(min_length=1)
    view_chars: int | None = Field(default=None, gt=0)
    """None never splits: the whole text is one view."""
    attempts_column: str = Field(min_length=1)
    enabled: bool = True

    @staticmethod
    def get_column_emoji() -> str:
        return "D"

    @property
    def required_columns(self) -> list[str]:
        return [COL_TEXT]

    @property
    def reads_column(self) -> str:
        return f"{self.attempts_column}__reads__raw"

    @property
    def side_effect_columns(self) -> list[str]:
        return [self.attempts_column, self.reads_column] if self.enabled else []

    def get_model_aliases(self) -> list[str]:
        return [self.model_alias] if self.enabled else []


class AugmentationConfig(SingleColumnConfig):
    """Model-backed occurrence-specific augmentation column."""

    column_type: Literal["anonymizer-augmentation"] = "anonymizer-augmentation"  # ty: ignore[invalid-mutable-override]
    model_alias: str = Field(min_length=1)
    prompt_template: str = Field(repr=False)
    system_prompt: str | None = Field(default=None, repr=False)
    allowed_entity_labels: list[str] | None = None
    excluded_entity_labels: list[str] = Field(default_factory=list)
    enabled: bool = True
    regex_constrained_entity_labels: list[str] = Field(default_factory=list)
    configured_entity_labels: list[str] = Field(default_factory=list)
    """The effective configured labels (entity labels and regex rule labels): exempt from the label-shape check."""
    view_chars: int | None = Field(default=None, gt=0)
    """A longer Record text is read in views, one augmenter call each; None never splits."""

    @staticmethod
    def get_column_emoji() -> str:
        return "A"

    @property
    def required_columns(self) -> list[str]:
        return [
            RECORD_ID_COLUMN,
            COL_TEXT,
            COL_SEED_DETECTION_RESULT,
        ]

    @property
    def side_effect_columns(self) -> list[str]:
        return [
            COL_AUGMENTATION_DETECTION_RESULT,
            COL_AUGMENTATION_RESPONSE_FORMAT,
            COL_AUGMENTATION_ATTEMPTS,
        ]

    def get_model_aliases(self) -> list[str]:
        return [self.model_alias] if self.enabled else []


class DetectionTransformOperation(StrEnum):
    PREPARE_DETECTOR_SOURCE = auto()
    COMBINE_DETECTOR_OUTPUTS = auto()
    PARSE_DETECTED_ENTITIES = auto()
    PREPARE_VALIDATION_INPUTS = auto()
    ADMIT_VALIDATION_DECISIONS = auto()
    APPLY_VALIDATION_TO_SEED_ENTITIES = auto()
    MERGE_AND_BUILD_CANDIDATES = auto()
    FINALIZE_ENTITIES = auto()


class DetectionTransformConfig(SingleColumnConfig):
    column_type: Literal["anonymizer-detection-transform"] = "anonymizer-detection-transform"  # ty: ignore[invalid-mutable-override]
    operation: DetectionTransformOperation
    excluded_entity_labels: list[str] = Field(default_factory=list)
    allowed_entity_labels: list[str] | None = None
    regex_constrained_entity_labels: list[str] = Field(default_factory=list)
    detection_result_id: str = SEED_DETECTION_RESULT_ID
    source_instance: str = "gliner"
    detector_skipped: bool = False
    reads_columns: list[str] = Field(default_factory=list)
    detector_raw_columns: list[str] = Field(default_factory=list)
    """COMBINE_DETECTOR_OUTPUTS only: each detector's raw output column, main detector first."""
    augmenter_protected_labels: list[str] | None = None
    """For ADMIT_VALIDATION_DECISIONS: labels whose context-verified tier-1 augmenter observations a validator drop keeps. None keeps
    none, which is `AugmenterValues.VALIDATE`; the workflow passes the configured labels for the user default,
    `PROTECT`."""

    _REQUIRED_COLUMNS: ClassVar[dict[DetectionTransformOperation, list[str]]] = {
        DetectionTransformOperation.PREPARE_DETECTOR_SOURCE: [COL_TEXT],
        DetectionTransformOperation.COMBINE_DETECTOR_OUTPUTS: [],
        DetectionTransformOperation.PARSE_DETECTED_ENTITIES: [
            RECORD_ID_COLUMN,
            COL_TEXT,
            COL_RAW_DETECTED,
            COL_REGEX_DETECTION_RESULTS,
        ],
        DetectionTransformOperation.PREPARE_VALIDATION_INPUTS: [COL_TEXT, COL_SEED_ENTITIES],
        DetectionTransformOperation.ADMIT_VALIDATION_DECISIONS: [
            COL_SEED_DETECTION_RESULT,
            COL_AUGMENTATION_DETECTION_RESULT,
            COL_VALIDATION_DECISIONS,
            COL_VALIDATION_INVENTORIES,
            COL_REGEX_DETECTION_RESULTS,
        ],
        DetectionTransformOperation.APPLY_VALIDATION_TO_SEED_ENTITIES: [
            COL_TEXT,
            COL_SEED_DETECTION_RESULT,
            COL_AUGMENTATION_DETECTION_RESULT,
            COL_ADMISSION_RESULTS,
            COL_REGEX_DETECTION_RESULTS,
        ],
        DetectionTransformOperation.MERGE_AND_BUILD_CANDIDATES: [
            COL_TEXT,
            COL_ADMITTED_CANDIDATES,
            COL_AUGMENTED_CANDIDATES,
        ],
        DetectionTransformOperation.FINALIZE_ENTITIES: [
            COL_TEXT,
            COL_RECONCILED_CANDIDATES,
        ],
    }
    _SIDE_EFFECT_COLUMNS: ClassVar[dict[DetectionTransformOperation, list[str]]] = {
        DetectionTransformOperation.PREPARE_DETECTOR_SOURCE: [],
        DetectionTransformOperation.COMBINE_DETECTOR_OUTPUTS: [COL_DETECTOR_ORIGINS],
        DetectionTransformOperation.PARSE_DETECTED_ENTITIES: [
            COL_SEED_DETECTION_RESULT,
            COL_TAG_NOTATION,
        ],
        DetectionTransformOperation.PREPARE_VALIDATION_INPUTS: [],
        DetectionTransformOperation.ADMIT_VALIDATION_DECISIONS: [COL_AUGMENTATION_ADMISSION_RESULTS],
        DetectionTransformOperation.APPLY_VALIDATION_TO_SEED_ENTITIES: [
            COL_ADMITTED_CANDIDATES,
            COL_AUGMENTED_CANDIDATES,
            COL_INITIAL_TAGGED_TEXT,
            COL_SEED_ENTITIES_JSON,
        ],
        DetectionTransformOperation.MERGE_AND_BUILD_CANDIDATES: [
            COL_RECONCILED_CANDIDATES,
            COL_VALIDATION_CANDIDATES,
        ],
        DetectionTransformOperation.FINALIZE_ENTITIES: [COL_TAGGED_TEXT],
    }

    @staticmethod
    def get_column_emoji() -> str:
        return "A"

    @property
    def required_columns(self) -> list[str]:
        operation = DetectionTransformOperation(self.operation)
        if operation == DetectionTransformOperation.COMBINE_DETECTOR_OUTPUTS:
            return [COL_TEXT, *self.detector_raw_columns]
        if operation == DetectionTransformOperation.PARSE_DETECTED_ENTITIES:
            extra = [COL_DETECTOR_ORIGINS] if len(self.reads_columns) > 1 else []
            return [*self._REQUIRED_COLUMNS[operation], *extra, *(f"{c}__raw" for c in self.reads_columns)]
        return self._REQUIRED_COLUMNS[operation]

    @property
    def side_effect_columns(self) -> list[str]:
        return [*self._SIDE_EFFECT_COLUMNS[DetectionTransformOperation(self.operation)], *self.reads_columns]


class ChunkedValidationConfig(SingleColumnConfig):
    column_type: Literal["anonymizer-chunked-validation"] = "anonymizer-chunked-validation"  # ty: ignore[invalid-mutable-override]
    enabled: bool = True
    pool: list[str] = Field(min_length=1)
    max_entities_per_call: int = Field(gt=0)
    excerpt_window_chars: int = Field(gt=0)
    max_parallel_chunks: int | None = Field(default=None, gt=0)
    single_chunk_full_text: bool = True
    prompt_template: str = Field(repr=False)
    system_prompt: str | None = Field(default=None, repr=False)
    allowed_entity_labels: list[str] | None = None
    excluded_entity_labels: list[str] = Field(default_factory=list)

    @staticmethod
    def get_column_emoji() -> str:
        return "A"

    @property
    def required_columns(self) -> list[str]:
        return [
            COL_TEXT,
            COL_SEED_DETECTION_RESULT,
            COL_AUGMENTATION_DETECTION_RESULT,
            COL_TAG_NOTATION,
            COL_REGEX_DETECTION_RESULTS,
        ]

    @property
    def side_effect_columns(self) -> list[str]:
        return [COL_VALIDATION_INVENTORIES]

    def get_model_aliases(self) -> list[str]:
        return list(self.pool) if self.enabled else []


class CallerValidationConfig(SingleColumnConfig):
    """A caller's own EntityValidator, carried by an in-process id. It calls no model."""

    column_type: Literal["anonymizer-caller-validation"] = "anonymizer-caller-validation"  # ty: ignore[invalid-mutable-override]
    validator_id: str
    allowed_entity_labels: list[str] | None = None
    excluded_entity_labels: list[str] = Field(default_factory=list)

    @staticmethod
    def get_column_emoji() -> str:
        return "A"

    @property
    def required_columns(self) -> list[str]:
        return [COL_TEXT, COL_SEED_DETECTION_RESULT, COL_AUGMENTATION_DETECTION_RESULT, COL_REGEX_DETECTION_RESULTS]

    @property
    def side_effect_columns(self) -> list[str]:
        return [COL_VALIDATION_INVENTORIES]

    def get_model_aliases(self) -> list[str]:
        return []


class RegexDetectionConfig(SingleColumnConfig):
    """Serializable local regex-detection column configuration."""

    column_type: Literal["anonymizer-regex-detection"] = "anonymizer-regex-detection"  # ty: ignore[invalid-mutable-override]
    rules: list[ResolvedRegexRule]
    timeout_seconds: float = Field(
        gt=0, allow_inf_nan=False, description="Smallest per-rule, per-record budget, in CPU seconds."
    )
    timeout_seconds_per_million_characters: float = Field(
        default=DEFAULT_REGEX_TIMEOUT_SECONDS_PER_MILLION_CHARACTERS,
        gt=0,
        allow_inf_nan=False,
        description="Per-rule budget in CPU seconds per million Unicode code points of the record.",
    )
    max_matches_per_rule: int = Field(gt=0)

    @staticmethod
    def get_column_emoji() -> str:
        return "A"

    @property
    def required_columns(self) -> list[str]:
        return [RECORD_ID_COLUMN, COL_TEXT]

    @property
    def side_effect_columns(self) -> list[str]:
        return [COL_REGEX_ACCEPTED_ENTITIES, COL_REGEX_VALIDATION_TRACE, COL_REGEX_DETECTION_RESULTS]
