# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)


class DetectionModelSelection(BaseModel):
    """Model aliases for the entity detection pipeline.

    ``entity_decider`` names a model config whose provider serves the System One decision API (``/systemone``). It
    keeps, drops or relabels every candidate span; its calibration comes from ``anonymizer.config.decision``.
    """

    entity_detector: str
    entity_decider: str
    entity_augmenter: str
    latent_detector: str

    @model_validator(mode="before")
    @classmethod
    def reject_entity_validator(cls, data: Any) -> Any:
        if isinstance(data, dict) and "entity_validator" in data:
            raise ValueError(
                "entity_validator no longer exists: candidates are judged by a decision model. "
                "Set entity_decider to a model alias served over the System One API."
            )
        return data


class ReplaceModelSelection(BaseModel):
    """Model aliases for the replacement pipeline."""

    replacement_generator: str


class RewriteModelSelection(BaseModel):
    """Model aliases for rewrite; an omitted entity classifier reuses the disposition analyzer."""

    domain_classifier: str
    disposition_analyzer: str
    entity_classifier: str = Field(default_factory=lambda data: data["disposition_analyzer"])
    meaning_extractor: str
    qa_generator: str
    rewriter: str
    evaluator: str
    repairer: str


class EvaluateModelSelection(BaseModel):
    """Model aliases for the LLM-as-judge evaluation step.

    These roles are only consumed by :meth:`Anonymizer.evaluate` — they are not
    needed at anonymization time. Keeping them in their own section lets
    ``preview()`` / ``run()`` validate only the roles that produce anonymized
    output, while ``evaluate(...)`` validates the roles that score it.
    """

    entity_coverage_judge: str
    detection_validity_judge: str
    replace_type_fidelity_judge: str
    replace_relational_consistency_judge: str
    replace_attribute_fidelity_judge: str
    rewrite_judge: str


class ModelSelection(BaseModel):
    """Model alias selections for all pipelines, loaded from YAML defaults via ``load_default_model_selection()``."""

    detection: DetectionModelSelection
    replace: ReplaceModelSelection
    rewrite: RewriteModelSelection
    evaluate: EvaluateModelSelection
