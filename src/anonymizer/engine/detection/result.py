# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a detector returns, and the one conversion from it to the frame later steps read.

Every detector returns a ``DetectorResult``: one ``DetectorRow`` per answered input record, named by the input's
``_anonymizer_record_id``, plus the records it failed. The built-in ``EntityDetectionWorkflow`` also sets the result's
private ``_diagnostics`` to its own frame, whose diagnostic columns the render joins back. The seam validates and
renders every result the same way and hands the later steps an ``DetectionFrame`` whose rows are input rows, in
input order, carrying their input record id.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import pandas as pd

from anonymizer.engine.constants import (
    COL_ENTITIES_BY_VALUE,
    COL_FINAL_ENTITIES,
    COL_LATENT_ENTITIES,
    COL_TAG_NOTATION,
    COL_TAGGED_TEXT,
    COL_TEXT,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.postprocess import EntitySpan, build_tagged_text, get_tag_notation
from anonymizer.engine.errors import InvalidDetectorResultError
from anonymizer.engine.graph_core.authoring import span_problem
from anonymizer.engine.ndd.failed_record import FailedRecord
from anonymizer.engine.protection_policy import FailureReason, FailureStep
from anonymizer.engine.row_partitioning import cell_text
from anonymizer.engine.schemas import EntitiesByValueSchema, EntitiesSchema, LatentEntitySchema
from anonymizer.engine.schemas.detection import EntityByValueSchema


@dataclass(frozen=True)
class DetectionFrame:
    """The detection frame later steps read, the records detection failed, and each row's input position."""

    dataframe: pd.DataFrame
    failed_records: list[FailedRecord]
    source_positions: tuple[int, ...] = ()
    # The detection's effective labels, in their configured spelling: the only labels an advisory may name. The
    # facade sets them; a frame built elsewhere has none.
    labels: tuple[str, ...] = ()
    include_origins: bool = False
    # A detector can also explicitly fail a record with the same reason the host uses for an omission.
    omitted_ids: frozenset[str] = field(default_factory=frozenset, repr=False)
    # Input positions, including omissions. No raw path or contributor metadata goes to the model.
    contributions: dict[int, SpanContributions] = field(default_factory=dict, repr=False)


# The three types stay plain frozen dataclasses, like ``FailedRecord``: constructing one never raises, and the seam
# (``validate_detector_result``) is the one place that checks them. Each type carries its own rules.


@dataclass(frozen=True)
class DetectedSpan:
    """One detected span: ``text[start:end] == value``, half-open, non-empty and labelled."""

    start: int
    end: int
    label: str
    value: str
    score: float = 1.0
    source: str = "detector"

    def _to_entity(self) -> dict[str, object]:
        """The span as a ``final_entities`` entry, with the keys and the ``id`` the built-in detector writes."""
        return {
            "id": f"{self.label}_{self.start}_{self.end}",
            "value": self.value,
            "label": self.label,
            "start_position": self.start,
            "end_position": self.end,
            "score": self.score,
            "source": self.source,
        }

    def _to_standoff(self, entity_id: str) -> EntitySpan:
        """The span as a standoff ``EntitySpan`` named ``entity_id``, for tagging."""
        return EntitySpan(entity_id, self.value, self.label, self.start, self.end, self.score, self.source)

    def _mistyped_field(self) -> str:
        """The first field of the wrong type, or "": ``start`` and ``end`` are ints, ``value``, ``label`` and
        ``source`` are strings and ``score`` is a number (a bool is neither). Whether the span keeps the span contract
        is the detect step's check, per record."""
        checks = {
            "start": _integer(self.start),
            "end": _integer(self.end),
            "label": isinstance(self.label, str),
            "value": isinstance(self.value, str),
            "score": _integer(self.score) or isinstance(self.score, float),
            "source": isinstance(self.source, str),
        }
        return next((name for name, ok in checks.items() if not ok), "")


@dataclass(frozen=True, repr=False)
class SpanContributions:
    """Detector spans before the fold, separate from the caller's exact declarations on that input."""

    declared: tuple[DetectedSpan, ...]
    detected: tuple[DetectedSpan, ...]


@dataclass(frozen=True)
class DetectorRow:
    """A detector's answer for one input record, named by that record's ``_anonymizer_record_id``.

    ``extra_values`` are ``(value, label)`` pairs reported without a span; ``latent`` feeds Rewrite's latent stage.
    In Rewrite, a row with latent entries and no spans is rewritten; ``latent=()`` means none were found.
    """

    record_id: str
    spans: tuple[DetectedSpan, ...] = ()
    extra_values: tuple[tuple[str, str], ...] = ()
    latent: tuple[LatentEntitySchema, ...] = ()

    def _problem(self, ids: set[str], position: int = 0) -> str:
        """The first rule the row breaks, or "", naming the row by its ``position`` in ``DetectorResult.rows``.

        The rules: its collections are tuples or lists, it names one of the input ``ids``, each span is well typed, each
        latent entry is a ``LatentEntity`` and each extra value is a non-empty ``(value, label)`` pair of strings. The
        record id is not echoed: a detector may put record text in it.
        """
        row = f"DetectorResult.rows[{position}]"
        if problem := _id_problem(self.record_id, ids, "row"):
            return problem
        if not all(_sequence(part) for part in (self.spans, self.extra_values, self.latent)):
            return f"{row}: spans, extra_values and latent must each be a tuple or a list"
        for index, span in enumerate(self.spans):  # name the field and its type, never the span's text
            if not isinstance(span, DetectedSpan):
                return f"{row} has a malformed span {index}: {type(span).__name__}, not DetectedSpan"
            if field := span._mistyped_field():
                kind = type(getattr(span, field)).__name__
                return f"{row} has a malformed span {index}: {field} is {kind}"
        if any(not isinstance(entity, LatentEntitySchema) for entity in self.latent):
            return f"{row} has a latent entry that is not a LatentEntity"
        if any(not _value_label_pair(pair) for pair in self.extra_values):
            return f"{row} has an extra value that is not a non-empty (value, label) pair"
        return ""


@dataclass(frozen=True)
class DetectorResult:
    """A custom detector's return value: the rows it answered and the records it failed (step ``detect``)."""

    rows: tuple[DetectorRow, ...] = ()
    failed: tuple[FailedRecord, ...] = ()
    # The built-in detector's own frame (one row per answered record, with the record id column), whose diagnostic
    # columns the render joins back by record id for traces, storage and per-record measurement. Not a constructor
    # argument: only the built-in detector sets it.
    _diagnostics: pd.DataFrame | None = field(default=None, init=False, compare=False, repr=False)

    def _problem(self, ids: set[str]) -> str:
        """The first rule the result breaks, or "": its collections are tuples or lists, each row keeps the row rules,
        each failure is a ``FailedRecord`` with a string step and reason that names one of the input ``ids``, and no
        id is answered twice or both answered and failed."""
        if not _sequence(self.rows) or not _sequence(self.failed):
            return "DetectorResult.rows and .failed must each be a tuple or a list"
        seen: set[str] = set()
        for position, row in enumerate(self.rows):
            if not isinstance(row, DetectorRow):
                return f"DetectorResult.rows holds a {type(row).__name__}, not a DetectorRow"
            if problem := row._problem(ids, position):
                return problem
            if row.record_id in seen:
                return f"DetectorResult.rows[{position}] answers a record id that an earlier row answered"
            seen.add(row.record_id)
        for position, failure in enumerate(self.failed):
            if not isinstance(failure, FailedRecord) or not all(
                isinstance(v, str) for v in (failure.step, failure.reason)
            ):
                return "DetectorResult.failed holds an entry that is not a FailedRecord"
            if problem := _id_problem(failure.record_id, ids, "failure"):
                return problem
            if failure.record_id in seen:
                return f"DetectorResult.failed[{position}] names a record id that a row or an earlier failure names"
            seen.add(failure.record_id)
        return ""


def validate_detector_result(source: pd.DataFrame, result: object) -> DetectorResult:
    """``result`` when it can be placed against ``source``; else ``InvalidDetectorResultError`` with the first rule it
    breaks (``DetectorResult._problem``).

    A well-typed span that breaks the span contract (range, slice, an empty label, overlap) is not a batch error: it
    fails its own record at ``detect`` with that contract's reason.
    """
    if not isinstance(result, DetectorResult):
        raise InvalidDetectorResultError(
            f"detection_workflow.run returned {type(result).__name__}; return a DetectorResult "
            '(see "Custom detection workflows")'
        )
    if problem := result._problem(set(_input_ids(source))):
        raise InvalidDetectorResultError(problem)
    return result


def render_detector_result(
    source: pd.DataFrame,
    result: DetectorResult,
    *,
    declared: Mapping[str, tuple[DetectedSpan, ...]] | None = None,
    keep_spans: bool = False,
) -> DetectionFrame:
    """The frame later steps read for a validated ``result``: one row per answered input record, in input order.

    Each row keeps its input columns and gains ``final_entities`` (its spans), ``_entities_by_value`` (its spans'
    values plus its extra values), ``_tag_notation``, ``tagged_text`` (rendered from its spans) and
    ``_latent_entities``. A record neither answered nor failed fails with ``dropped_output``.
    """
    ids = _input_ids(source)
    position = {record_id: p for p, record_id in enumerate(ids)}
    rows = sorted(result.rows, key=lambda row: position[row.record_id])
    positions = tuple(position[row.record_id] for row in rows)
    contributions = {}
    if declared:
        # Only answered rows may gain mentions. Keep the detector diagnostics and every
        # original span. The ordinary span fold gives an exact tie to the first label and
        # keeps a larger covering claim regardless of which contributor supplied it.
        by_id = {row.record_id: tuple(row.spans) for row in rows}
        contributions = {position[key]: SpanContributions(spans, by_id.get(key, ())) for key, spans in declared.items()}
        rows = [
            replace(row, spans=(*(replace(s, source="structured") for s in spans), *row.spans))
            if (spans := declared.get(row.record_id))
            else row
            for row in rows
        ]
    elif keep_spans:
        # Retain a detached receipt for bound fields while the original row positions are known.
        contributions = {
            p: SpanContributions(
                (), tuple(DetectedSpan(s.start, s.end, s.label, s.value, s.score, s.source) for s in row.spans)
            )
            for p, row in zip(positions, rows, strict=True)
            if row.spans
        }
    frame = source.iloc[list(positions)].reset_index(drop=True)
    texts = [cell_text(t) for t in frame[COL_TEXT]] if COL_TEXT in frame.columns else [""] * len(rows)
    notations = [get_tag_notation(text) for text in texts]
    # The columns are written in the order the built-in detector writes them.
    frame[COL_TAG_NOTATION] = notations
    frame[COL_TAGGED_TEXT] = [
        build_tagged_text(text, _tag_spans(text, row.spans), notation=notation)
        for text, row, notation in zip(texts, rows, notations)
    ]
    frame[COL_LATENT_ENTITIES] = [
        {"latent_entities": [entity.model_dump(mode="json") for entity in row.latent]} for row in rows
    ]
    frame[COL_FINAL_ENTITIES] = [{"entities": [s._to_entity() for s in row.spans]} for row in rows]
    frame[COL_ENTITIES_BY_VALUE] = [_by_value(row) for row in rows]
    named = {row.record_id for row in rows} | {failure.record_id for failure in result.failed}
    dropped = [
        FailedRecord(record_id, FailureStep.DETECT, FailureReason.DROPPED_OUTPUT)
        for record_id in ids
        if record_id not in named
    ]
    if isinstance(result._diagnostics, pd.DataFrame):
        frame = _with_diagnostics(frame, result._diagnostics)
    return DetectionFrame(
        frame,
        [*result.failed, *dropped],
        positions,
        omitted_ids=frozenset(f.record_id for f in dropped),
        contributions=contributions,
    )


def _with_diagnostics(rendered: pd.DataFrame, builtin: pd.DataFrame) -> pd.DataFrame:
    """The built-in detector's own rows, in ``rendered``'s order, with the detection columns taken from ``rendered``.

    The built-in frame keeps its column order, its diagnostic columns and its ``_tag_notation`` (the same
    ``get_tag_notation`` of the same text). Its latent column is replaced when it has one; Replace's frame has none and
    gains none."""
    by_id = builtin.set_index(builtin[RECORD_ID_COLUMN].astype(str), drop=False)
    joined = by_id.loc[[str(i) for i in rendered[RECORD_ID_COLUMN]]].reset_index(drop=True)
    for column in (COL_TAGGED_TEXT, COL_LATENT_ENTITIES, COL_FINAL_ENTITIES, COL_ENTITIES_BY_VALUE):
        if column in joined.columns or column != COL_LATENT_ENTITIES:
            joined[column] = rendered[column].to_list()
    if COL_TAG_NOTATION not in joined.columns:
        joined[COL_TAG_NOTATION] = rendered[COL_TAG_NOTATION].to_list()
    return joined


def _sequence(value: object) -> bool:
    """Only a tuple or a list is accepted: an iterator would be consumed by validation, and ``None`` or a number is
    not a collection."""
    return isinstance(value, (tuple, list))


def _integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _value_label_pair(pair: object) -> bool:
    return isinstance(pair, tuple) and len(pair) == 2 and all(isinstance(v, str) and v for v in pair)


def _input_ids(source: pd.DataFrame) -> list[str]:
    return [str(i) for i in source[RECORD_ID_COLUMN]]


def _id_problem(record_id: object, ids: set[str], what: str) -> str:
    if not isinstance(record_id, str) or record_id not in ids:
        # The id is not echoed: a detector that puts record text in the id field would print it.
        return f"a DetectorResult {what} names a {type(record_id).__name__} id that is not an input record id"
    return ""


def _tag_spans(text: str, spans: tuple[DetectedSpan, ...]) -> list[EntitySpan]:
    """The spans to tag, outer first: those that keep the span rule (``span_problem``, which the detect step's check
    also applies), less any that overlaps one already taken. A span that breaks the contract fails its record at
    ``detect``, so it only needs to leave the rendering well formed."""
    taken: list[DetectedSpan] = []
    for s in sorted(spans, key=lambda s: (s.start, -s.end)):
        # The seam accepts any int offset; the rule wants the exact type.
        sound = not span_problem(text, int(s.start), int(s.end), s.label, s.value)
        if sound and all(s.start >= t.end or s.end <= t.start for t in taken):
            taken.append(s)
    return [s._to_standoff(f"e{i}") for i, s in enumerate(taken)]


def _by_value(row: DetectorRow) -> dict[str, Any]:
    """The row's spans' values and its extra values with their labels (``by_value_cell``), empty labels skipped."""
    return by_value_cell([*((s.value, s.label) for s in row.spans), *row.extra_values])


def _build_entities_by_value(final_entities_raw: object) -> dict[str, Any]:
    """The by-value view of a ``final_entities`` cell (``by_value_cell``), every value and label kept."""
    parsed = EntitiesSchema.from_raw(final_entities_raw)
    return by_value_cell(((e.value, e.label) for e in parsed.entities), keep_empty=True)


def by_value_cell(pairs: Iterable[tuple[str, str]], *, keep_empty: bool = False) -> dict[str, Any]:
    """The ``_entities_by_value`` cell for ``(value, label)`` pairs: each value with its labels, sorted by value and
    then label.

    The render skips an empty value and an empty label (keeping the value). A view derived from a frame's
    ``final_entities`` (``keep_empty=True``) keeps both, as it always has; the two differ only on empty values and
    labels."""
    labels: dict[str, set[str]] = {}
    for value, label in pairs:
        if value or keep_empty:
            listed = labels.setdefault(value, set())
            if label or keep_empty:
                listed.add(label)
    items = [EntityByValueSchema(value=v, labels=sorted(ls)) for v, ls in sorted(labels.items())]
    return EntitiesByValueSchema(entities_by_value=items).model_dump(mode="json")
