# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How a decision model's answers become keep / drop / relabel decisions for detected spans.

A decision model answers questions about one marked span with probabilities: P(the span is sensitive information
to protect) and a distribution over entity labels. A :class:`DecisionProfile` turns those into decisions:

* the final label is the top label when it beats the proposed label by more than ``relabel_margin``, else the
  proposed label;
* the span is dropped when P(keep) for the final label's family is below ``keep_threshold``;
* otherwise it is kept, with the final label.

The settings only work together with the model they were tuned for: models calibrate P(keep) differently, and a
question set that helps one model can hurt another. So each calibrated model has its own profile in
:data:`CALIBRATED_DECISION_PROFILES`, selected from the decision model's id. A model without a calibrated profile
needs an explicit ``Detect(decision=DecisionProfile(...))``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from anonymizer.folds import label_key

DecisionQuestionSet = Literal["typed", "typed_all"]


class DecisionProfile(BaseModel):
    """Calibration that turns one decision model's answers into keep / drop / relabel decisions.

    Attributes:
        question_set: ``"typed"`` asks the keep question of the proposed label's family, and asks again with the new
            family's question when the label answer moves the span to another family. ``"typed_all"`` asks all four
            family questions in one request.
        keep_threshold: Drop a span when P(keep) is below this.
        relabel_margin: Relabel a kept span only when the top label beats the proposed label by more than this.
        context_chars: Characters of record text shown on each side of the marked span.
        max_label_options: Largest number of options the model's route accepts in one label question; a longer label
            list is split into several questions. ``None`` means no limit.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    question_set: DecisionQuestionSet = "typed"
    keep_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    relabel_margin: float = Field(default=0.2, ge=0.0, le=1.0)
    context_chars: int = Field(default=500, gt=0)
    max_label_options: int | None = Field(default=None, ge=2)


# Thresholds selected on the decision-model benchmark's dev split with a rule fixed in advance: the highest dev
# accuracy whose dev recall of sensitive spans is at least 0.996. Keys are model ids without the provider prefix.
CALIBRATED_DECISION_PROFILES: dict[str, DecisionProfile] = {
    "pplx-decider-v1.2": DecisionProfile(question_set="typed", keep_threshold=0.5, relabel_margin=0.2),
    "pplx-decider-v1.3": DecisionProfile(question_set="typed", keep_threshold=0.5, relabel_margin=0.2),
    "d3-ultra": DecisionProfile(question_set="typed", keep_threshold=0.5, relabel_margin=0.2),
}


def calibrated_decision_profile(model: str) -> DecisionProfile | None:
    """The calibrated profile for a decision model id (``perplexity/pplx-decider-v1.2`` or ``pplx-decider-v1.2``)."""
    return CALIBRATED_DECISION_PROFILES.get(label_key(model.strip().rsplit("/", 1)[-1]))


def resolve_decision_profile(model: str, override: DecisionProfile | None) -> DecisionProfile:
    """The profile for a run: the explicit override, else the model's calibrated profile.

    Raises:
        ValueError: The model has no calibrated profile and no override was given.
    """
    if override is not None:
        return override
    profile = calibrated_decision_profile(model)
    if profile is None:
        raise ValueError(
            f"Decision model {model!r} has no calibrated profile. Calibrated models: "
            f"{', '.join(sorted(CALIBRATED_DECISION_PROFILES))}. To use another model, calibrate it and pass "
            "Detect(decision=DecisionProfile(keep_threshold=..., relabel_margin=...))."
        )
    return profile
