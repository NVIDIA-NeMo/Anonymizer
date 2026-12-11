# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decision-model validation of every candidate in a record.

Candidates come from the detector, regex rules routed to validation, the augmenter, and the repeat occurrences built
here. Each one is judged on its own, in its own context, by the decision model. The results are written in the same
request-scoped shape the admission step consumes (``COL_VALIDATION_INVENTORIES`` and ``COL_VALIDATION_DECISIONS``),
as one request covering the whole record.

Failure contract: a decision-model request that still fails after its retries raises out of the generator, so the
row fails and ``NddAdapter.run_workflow`` reports it as a ``FailedRecord``. No candidate is admitted or dropped on a
guess.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from anonymizer.config.decision import DecisionProfile
from anonymizer.engine.constants import (
    COL_REPEAT_DETECTION_RESULT,
    COL_TEXT,
    COL_VALIDATION_DECISIONS,
    COL_VALIDATION_INVENTORIES,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.backend import load_candidate_detection_results
from anonymizer.engine.detection.decision.client import SystemOneClient
from anonymizer.engine.detection.decision.judge import LabelMenu, SpanQuery, decide_spans
from anonymizer.engine.detection.decision.repeats import build_repeat_detection_result
from anonymizer.engine.schemas import (
    AdmissionRoute,
    EffectiveLabelPolicy,
    Observation,
    RawValidationDecisionSchema,
    SourceTextRef,
    SourceView,
    ValidationChoice,
    ValidationInventoryEntry,
    ValidationRequestDecisionSet,
    ValidationRequestDecisionSets,
    ValidationRequestInventory,
)
from anonymizer.folds import label_key

DECISION_REQUEST_ID = "decision-request-1"


class DecisionValidationParams(BaseModel):
    """Run settings for :func:`decision_validate_row_async`.

    Attributes:
        profile: Calibration for the configured decision model.
        labels: Label options for the label question (the run's labels).
        label_examples: Configured examples shown with label options, by label.
        allowed_entity_labels: Strict label allowlist, or ``None`` when labels are open.
        excluded_entity_labels: Labels never admitted.
    """

    profile: DecisionProfile
    labels: list[str] = Field(min_length=1)
    label_examples: dict[str, list[str]] = Field(default_factory=dict)
    allowed_entity_labels: list[str] | None = None
    excluded_entity_labels: list[str] = Field(default_factory=list)


def _ordered(observations: list[Observation]) -> list[Observation]:
    return sorted(
        observations,
        key=lambda item: (
            item.start_position,
            item.end_position,
            label_key(item.label),
            item.detection_result_id,
            item.observation_id,
        ),
    )


async def decision_validate_row_async(
    row: dict[str, Any], params: DecisionValidationParams, client: SystemOneClient
) -> dict[str, Any]:
    """Build repeat candidates, judge every candidate routed to validation, and publish request-scoped decisions."""
    text = str(row.get(COL_TEXT, ""))
    source_view = SourceView(
        source_text_ref=SourceTextRef(record_id=str(row[RECORD_ID_COLUMN]), field_id=COL_TEXT),
        start_position=0,
        end_position=len(text),
    )
    batch = load_candidate_detection_results(row, include_repeats=False)
    repeats = build_repeat_detection_result(canonical_text=text, batch=batch, source_view=source_view)
    row[COL_REPEAT_DETECTION_RESULT] = repeats.model_dump(mode="json")

    candidates = _ordered(
        [
            observation
            for observation in (*batch.observations, *repeats.observations)
            if observation.admission_route is AdmissionRoute.llm_validation
        ]
    )
    if not candidates:
        row[COL_VALIDATION_INVENTORIES] = []
        row[COL_VALIDATION_DECISIONS] = ValidationRequestDecisionSets().model_dump(mode="json")
        return row

    decisions = await decide_spans(
        text=text,
        spans=[
            SpanQuery(value=item.value, label=item.label, start=item.start_position, end=item.end_position)
            for item in candidates
        ],
        menu=LabelMenu(labels=tuple(params.labels), examples=params.label_examples),
        profile=params.profile,
        client=client,
    )
    entries = tuple(
        ValidationInventoryEntry(
            alias=f"c{index}",
            observation_ref=observation.ref,
            value=observation.value,
            label=observation.label,
            start_position=observation.start_position,
            end_position=observation.end_position,
        )
        for index, observation in enumerate(candidates, start=1)
    )
    inventory = ValidationRequestInventory(
        request_id=DECISION_REQUEST_ID,
        source_text_ref=source_view.source_text_ref,
        context_view=source_view,
        source_context=text,
        effective_label_policy=EffectiveLabelPolicy.from_labels(
            allowed_labels=params.allowed_entity_labels,
            excluded_labels=params.excluded_entity_labels,
        ),
        entries=entries,
    )
    raw_decisions = tuple(
        RawValidationDecisionSchema(
            id=entry.alias,
            decision=ValidationChoice(decision.decision),
            proposed_label=decision.label if decision.decision == "reclass" else "",
            reason=f"p_keep={decision.p_keep:.4f}; requests={decision.requests}",
        )
        for entry, decision in zip(entries, decisions, strict=True)
    )
    row[COL_VALIDATION_INVENTORIES] = [inventory.model_dump(mode="json")]
    row[COL_VALIDATION_DECISIONS] = ValidationRequestDecisionSets(
        responses=(ValidationRequestDecisionSet(request_id=DECISION_REQUEST_ID, decisions=raw_decisions),)
    ).model_dump(mode="json")
    return row
