# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The values a workflow receives for one call: the resolved detection options and the run context."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum, auto
from typing import TYPE_CHECKING

from anonymizer.config.models import ModelSelection
from anonymizer.config.regex import BuiltinRegex, RegexLimits, RegexRule
from anonymizer.config.validator import EntityValidator, LLMValidator

if TYPE_CHECKING:
    from data_designer.config.models import ModelConfig


class AugmenterValues(StrEnum):
    """What a validator drop does to a value the augmenter proposed (`Detect.augmenter_values`).

    `protect` (what an unset `Detect.augmenter_values` resolves to with the LLM validator): a value found exactly as
    written, whose reply context (the text right before and after it) matches one of its occurrences, with one of the
    configured labels, stays protected under the label the augmenter gave it; a relabel still applies. Names stay
    protected, at the cost that an ordinary word the augmenter proposes ("May", "will") is redacted everywhere it
    occurs.
    `validate` (the default with a caller's `EntityValidator`) lets the validator decide every augmenter value,
    as it decides the detector's. A correct value the validator drops is then released with no advisory.

    Under both, a value found only by snapping to a longer word or by normalization, an occurrence with a particle
    attached, a value whose context matches none of its occurrences, and a label the augmenter made up, are decided by
    the validator.
    """

    PROTECT = auto()
    VALIDATE = auto()


@dataclass(frozen=True, kw_only=True)
class DetectionOptions:
    """What detection reads for one call: `Detect` resolved by `Detect.resolve()`."""

    entity_labels: tuple[str, ...] | None
    """The configured labels; None when `Detect.entity_labels` is unset."""
    ordered_labels: tuple[str, ...]
    """The effective labels, in the order sent to the detector and the detection prompts."""
    excluded_labels: tuple[str, ...]
    validator_examples: Mapping[str, tuple[str, ...]]
    """Built-in plus configured examples for every effective label."""
    augmenter_examples: Mapping[str, tuple[str, ...]]
    """Configured examples, for the effective labels that have them."""
    gliner_threshold: float
    validator: LLMValidator | EntityValidator
    detector_view_chars: int | None
    """The detector reads a longer Record in views of at most this many characters."""
    builtin_regexes: bool
    regex_rules: tuple[BuiltinRegex | RegexRule, ...]
    regex_limits: RegexLimits
    augmenter_values: AugmenterValues = AugmenterValues.PROTECT
    """The resolved value (`resolve_augmenter_values`); never None."""

    @property
    def strict_labels(self) -> bool:
        """True when final entities are restricted to the effective labels (entity_labels is set)."""
        return self.entity_labels is not None


@dataclass(frozen=True, kw_only=True)
class RunContext:
    """Facts of one call that are not user config. Built by the facade per call; never shared between calls."""

    model_configs: tuple[ModelConfig, ...]
    models: ModelSelection
    data_summary: str | None = None
    preview_num_records: int | None = None
