# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from enum import StrEnum, auto
from typing import ClassVar, Literal

from data_designer.config.base import SingleColumnConfig
from pydantic import Field

from anonymizer.config.decision import DecisionProfile
from anonymizer.config.regex import DEFAULT_REGEX_TIMEOUT_SECONDS_PER_MILLION_CHARACTERS
from anonymizer.engine.constants import (
    COL_ADMISSION_RESULTS,
    COL_ADMITTED_CANDIDATES,
    COL_AUGMENTATION_ATTEMPTS,
    COL_AUGMENTATION_DETECTION_RESULT,
    COL_AUGMENTATION_RESPONSE_FORMAT,
    COL_INITIAL_TAGGED_TEXT,
    COL_RAW_DETECTED,
    COL_RECONCILED_CANDIDATES,
    COL_REGEX_ACCEPTED_ENTITIES,
    COL_REGEX_DETECTION_RESULTS,
    COL_REGEX_VALIDATION_TRACE,
    COL_REPEAT_DETECTION_RESULT,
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


class AugmentationConfig(SingleColumnConfig):
    """Model-backed augmentation column.

    It reads only the record text, so DataDesigner runs it alongside the detector and regex columns. Its grounded
    occurrences are candidates for the decision model, not admitted directly.
    """

    column_type: Literal["anonymizer-augmentation"] = "anonymizer-augmentation"  # ty: ignore[invalid-mutable-override]
    model_alias: str = Field(min_length=1)
    prompt_template: str = Field(repr=False)
    system_prompt: str | None = Field(default=None, repr=False)
    enabled: bool = True

    @staticmethod
    def get_column_emoji() -> str:
        return "A"

    @property
    def required_columns(self) -> list[str]:
        return [RECORD_ID_COLUMN, COL_TEXT]

    @property
    def side_effect_columns(self) -> list[str]:
        return [
            COL_AUGMENTATION_DETECTION_RESULT,
            COL_AUGMENTATION_ATTEMPTS,
            COL_AUGMENTATION_RESPONSE_FORMAT,
        ]

    def get_model_aliases(self) -> list[str]:
        return [self.model_alias]


class DetectionTransformOperation(StrEnum):
    PREPARE_DETECTOR_SOURCE = auto()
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

    _REQUIRED_COLUMNS: ClassVar[dict[DetectionTransformOperation, list[str]]] = {
        DetectionTransformOperation.PREPARE_DETECTOR_SOURCE: [COL_TEXT],
        DetectionTransformOperation.PARSE_DETECTED_ENTITIES: [
            RECORD_ID_COLUMN,
            COL_TEXT,
            COL_RAW_DETECTED,
            COL_REGEX_DETECTION_RESULTS,
        ],
        DetectionTransformOperation.PREPARE_VALIDATION_INPUTS: [COL_TEXT, COL_SEED_ENTITIES],
        DetectionTransformOperation.ADMIT_VALIDATION_DECISIONS: [
            COL_SEED_DETECTION_RESULT,
            COL_REGEX_DETECTION_RESULTS,
            COL_AUGMENTATION_DETECTION_RESULT,
            COL_REPEAT_DETECTION_RESULT,
            COL_VALIDATION_DECISIONS,
            COL_VALIDATION_INVENTORIES,
        ],
        DetectionTransformOperation.APPLY_VALIDATION_TO_SEED_ENTITIES: [
            COL_TEXT,
            COL_SEED_DETECTION_RESULT,
            COL_REGEX_DETECTION_RESULTS,
            COL_AUGMENTATION_DETECTION_RESULT,
            COL_REPEAT_DETECTION_RESULT,
            COL_ADMISSION_RESULTS,
        ],
        DetectionTransformOperation.MERGE_AND_BUILD_CANDIDATES: [
            COL_TEXT,
            COL_ADMITTED_CANDIDATES,
        ],
        DetectionTransformOperation.FINALIZE_ENTITIES: [
            COL_TEXT,
            COL_RECONCILED_CANDIDATES,
        ],
    }
    _SIDE_EFFECT_COLUMNS: ClassVar[dict[DetectionTransformOperation, list[str]]] = {
        DetectionTransformOperation.PREPARE_DETECTOR_SOURCE: [],
        DetectionTransformOperation.PARSE_DETECTED_ENTITIES: [
            COL_SEED_DETECTION_RESULT,
            COL_TAG_NOTATION,
        ],
        DetectionTransformOperation.PREPARE_VALIDATION_INPUTS: [],
        DetectionTransformOperation.ADMIT_VALIDATION_DECISIONS: [],
        DetectionTransformOperation.APPLY_VALIDATION_TO_SEED_ENTITIES: [
            COL_ADMITTED_CANDIDATES,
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
        return self._REQUIRED_COLUMNS[DetectionTransformOperation(self.operation)]

    @property
    def side_effect_columns(self) -> list[str]:
        return self._SIDE_EFFECT_COLUMNS[DetectionTransformOperation(self.operation)]


class DecisionValidationConfig(SingleColumnConfig):
    """Decision-model keep / drop / relabel for every candidate, including the repeat occurrences it builds.

    ``model_alias`` names a model config whose provider serves the System One API; it is never called as a chat model.
    """

    column_type: Literal["anonymizer-decision-validation"] = "anonymizer-decision-validation"  # ty: ignore[invalid-mutable-override]
    model_alias: str = Field(min_length=1)
    profile: DecisionProfile
    labels: list[str] = Field(min_length=1)
    label_examples: dict[str, list[str]] = Field(default_factory=dict)
    allowed_entity_labels: list[str] | None = None
    excluded_entity_labels: list[str] = Field(default_factory=list)

    @staticmethod
    def get_column_emoji() -> str:
        return "A"

    @property
    def required_columns(self) -> list[str]:
        return [
            RECORD_ID_COLUMN,
            COL_TEXT,
            COL_SEED_DETECTION_RESULT,
            COL_REGEX_DETECTION_RESULTS,
            COL_AUGMENTATION_DETECTION_RESULT,
        ]

    @property
    def side_effect_columns(self) -> list[str]:
        return [COL_VALIDATION_INVENTORIES, COL_REPEAT_DETECTION_RESULT]

    def get_model_aliases(self) -> list[str]:
        # The decision model is called over System One, not as a DataDesigner chat model, so it declares no chat
        # alias: DataDesigner would otherwise run a chat-completion health check against it. Its config and
        # provider are still read from the model registry by alias.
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
