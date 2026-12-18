# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validation by a caller's own ``EntityValidator``, in place of the LLM validator.

The column writes the same ``COL_VALIDATION_INVENTORIES`` and ``COL_VALIDATION_DECISIONS`` as the LLM path, so
admission is unchanged. One request per row covers the whole text; a row with no candidates makes no call.

Failure contract. The caller's validator gets no retry. An exception, a return value that is not a sequence of
``EntityDecision``, or two answers for one id fail the row: the raised ``CallerValidatorError`` carries only a fixed
marker, never the caller's exception text, and ``NddAdapter.run_workflow`` reports the row as a ``FailedRecord``. An
omitted answer, and a foreign id (one that was not given), are left to admission: the candidate without an answer
becomes ``fallback_protected``.
"""

from __future__ import annotations

import contextlib
import inspect
import logging
import weakref
from collections import Counter
from collections.abc import Sequence
from typing import Any

from anonymizer.config.validator import EntityDecision, EntityValidator, ValidationCandidate
from anonymizer.engine.constants import (
    CALLER_VALIDATOR_DUPLICATE_ANSWERS,
    CALLER_VALIDATOR_INVALID_RETURN,
    CALLER_VALIDATOR_RAISED,
    COL_TEXT,
    COL_VALIDATION_DECISIONS,
    COL_VALIDATION_INVENTORIES,
)
from anonymizer.engine.detection.backend import load_seed_detection_results
from anonymizer.engine.detection.chunked_validation import (
    build_inventory_entries,
    build_validation_conflict_groups,
)
from anonymizer.engine.schemas import (
    EffectiveLabelPolicy,
    RawValidationDecisionSchema,
    ValidationRequestDecisionSet,
    ValidationRequestDecisionSets,
    ValidationRequestInventory,
)

logger = logging.getLogger(__name__)

_CALLER_VALIDATORS: weakref.WeakValueDictionary[str, EntityValidator] = weakref.WeakValueDictionary()
_STRONG_CALLER_VALIDATORS: dict[str, EntityValidator] = {}
CALLER_REQUEST_ID = "validation-request-1"


class CallerValidatorError(RuntimeError):
    """A caller's validator misbehaved. The message is one of the fixed markers in ``engine/constants.py``."""


def register_caller_validator(validator: EntityValidator) -> str:
    """An in-process id for ``validator``, which a serializable column config carries in its place."""
    validator_id = f"custom:{type(validator).__module__}:{type(validator).__qualname__}:{id(validator):x}"
    try:
        _CALLER_VALIDATORS[validator_id] = validator
    except TypeError:
        _STRONG_CALLER_VALIDATORS[validator_id] = validator
    return validator_id


def resolve_caller_validator(validator_id: str) -> EntityValidator:
    # `is None`, not `or`: a validator may define __bool__ or __len__.
    validator = _CALLER_VALIDATORS.get(validator_id)
    if validator is None:
        validator = _STRONG_CALLER_VALIDATORS.get(validator_id)
    if validator is None:
        raise ValueError("The caller's EntityValidator is not registered in this process.")
    return validator


def caller_validate_row(
    row: dict[str, Any],
    *,
    validator: EntityValidator,
    allowed_entity_labels: Sequence[str] | None,
    excluded_entity_labels: Sequence[str],
) -> dict[str, Any]:
    """Ask ``validator`` about the row's candidates and bind its answers to the request inventory."""
    text = str(row.get(COL_TEXT, ""))
    detection_result = load_seed_detection_results(row)
    groups = build_validation_conflict_groups(detection_result.observations)
    if not groups:
        row[COL_VALIDATION_INVENTORIES] = []
        row[COL_VALIDATION_DECISIONS] = ValidationRequestDecisionSets().model_dump(mode="json")
        return row
    _, entries = build_inventory_entries(groups)
    observations = {observation.ref: observation for observation in detection_result.observations}
    view = detection_result.source_view
    inventory = ValidationRequestInventory(
        request_id=CALLER_REQUEST_ID,
        source_text_ref=view.source_text_ref,
        context_view=view,
        source_context=text[view.start_position : view.end_position],
        effective_label_policy=EffectiveLabelPolicy.from_labels(
            allowed_labels=allowed_entity_labels,
            excluded_labels=excluded_entity_labels,
        ),
        entries=tuple(entries),
    )
    candidates = tuple(
        ValidationCandidate(
            id=entry.alias,
            value=entry.value,
            label=entry.label,
            start=entry.start_position,
            end=entry.end_position,
            source=observations[entry.observation_ref].source_kind,
        )
        for entry in entries
    )
    decisions = _call(validator, text, candidates)
    row[COL_VALIDATION_INVENTORIES] = [inventory.model_dump(mode="json")]
    row[COL_VALIDATION_DECISIONS] = ValidationRequestDecisionSets(
        responses=(ValidationRequestDecisionSet(request_id=CALLER_REQUEST_ID, decisions=decisions),)
    ).model_dump(mode="json")
    return row


def _call(
    validator: EntityValidator, text: str, candidates: tuple[ValidationCandidate, ...]
) -> tuple[RawValidationDecisionSchema, ...]:
    """Call ``validator`` and read its return value into decisions, or raise ``CallerValidatorError``.

    Everything that touches the caller's objects runs inside the ``try``: the call, iterating the return value, the
    type checks, re-validating each decision (``model_construct`` skips validation) and the duplicate count. Only a
    fixed marker leaves the block; logging and raising happen after it ends, so no exception chain, log record or
    failing log handler carries the caller's exception text or values.
    """
    failure: str | None = CALLER_VALIDATOR_RAISED
    raised: str | None = None
    decisions: tuple[RawValidationDecisionSchema, ...] = ()
    try:
        result = validator.validate_candidates(text, candidates)
        failure = CALLER_VALIDATOR_INVALID_RETURN
        decisions, failure = _read(result, candidates)
    except Exception as exc:
        # Only the type name leaves the block; the message may hold record text.
        raised = type(exc).__name__
    if failure is not None:
        if raised is not None:
            # A failing handler must not replace the record's fixed failure.
            with contextlib.suppress(Exception):
                logger.warning("caller validator failed with %s; the record fails", raised)
        raise CallerValidatorError(failure)
    return decisions


def _read(
    result: object, candidates: tuple[ValidationCandidate, ...]
) -> tuple[tuple[RawValidationDecisionSchema, ...], str | None]:
    """The decisions in ``result``, and the failure marker or None. May raise; ``_call`` guards it."""
    if inspect.isawaitable(result):
        close = getattr(result, "close", None)
        if callable(close):
            close()
        return (), CALLER_VALIDATOR_INVALID_RETURN
    if isinstance(result, (str, bytes)) or not isinstance(result, Sequence):
        return (), CALLER_VALIDATOR_INVALID_RETURN
    items = tuple(result)
    if not all(isinstance(item, EntityDecision) for item in items):
        return (), CALLER_VALIDATOR_INVALID_RETURN
    # Re-validate from the fields as plain values: an instance built with model_construct, or a subclass, is checked.
    checked = tuple(
        EntityDecision.model_validate({name: getattr(item, name) for name in EntityDecision.model_fields})
        for item in items
    )
    given = {candidate.id for candidate in candidates}
    counts = Counter(decision.id for decision in checked if decision.id in given)
    if any(count > 1 for count in counts.values()):
        return (), CALLER_VALIDATOR_DUPLICATE_ANSWERS
    decisions = tuple(
        RawValidationDecisionSchema(
            id=decision.id,
            decision=decision.decision,
            proposed_label=decision.label or "",
            score=decision.score,
        )
        for decision in checked
    )
    return decisions, None
