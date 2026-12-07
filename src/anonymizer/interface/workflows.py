# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Protocols for workflows passed to `Anonymizer`, and the types they receive and return."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from anonymizer.config.options import DetectionOptions, RunContext
from anonymizer.engine.detection.result import DetectedSpan, DetectorResult, DetectorRow

if TYPE_CHECKING:
    import pandas as pd

    from anonymizer.config.rewrite import PrivacyGoal

__all__ = ["DetectedSpan", "DetectionOptions", "DetectionWorkflow", "DetectorResult", "DetectorRow", "RunContext"]


class DetectionWorkflow(Protocol):
    """A detection workflow, as passed to `Anonymizer(detection_workflow=...)`.

    Input frame: one row per target. The text is in the column `"__nemo_anonymizer_text_input__"` and the row id
    in `"_anonymizer_record_id"`.

    Result: a `DetectorResult` with one `DetectorRow(record_id, spans, extra_values, latent)` per answered input
    record, named by its `"_anonymizer_record_id"`, and the records the workflow failed in `failed`. A record named in
    neither fails with `dropped_output`; a result that cannot be placed against the input raises
    `InvalidDetectorResultError` before any model call. Only the built-in `EntityDetectionWorkflow` class itself
    returns a detection frame, and it is not a `DetectionWorkflow`.

    A workflow must apply `options.builtin_regexes`, `options.regex_rules` and `options.regex_limits`, or raise when
    it cannot: `Anonymizer` does not check what an injected workflow supports.
    """

    def run(
        self,
        dataframe: pd.DataFrame,
        *,
        options: DetectionOptions,
        context: RunContext,
        latent_goal: PrivacyGoal | None = None,
    ) -> DetectorResult:
        """Detect entities in `dataframe`. `options` is the call's `Detect.resolve()`; `latent_goal` is the Rewrite
        privacy goal, or None when there is no latent-entity stage."""
        ...
