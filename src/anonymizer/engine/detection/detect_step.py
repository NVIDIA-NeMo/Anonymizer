# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ``detect`` step shared by the Replace and Rewrite invocations.

One phase-scoped operation calls the caller's detector over the whole input frame and publishes, per surviving row,
its accepted mentions and its ``DetectionEvidence``. The caller reads what the detector returned from a
``DetectState``.
"""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import StrEnum, auto
from itertools import repeat
from typing import Any, NewType, cast

import pandas as pd

from anonymizer.engine.cells import to_python
from anonymizer.engine.constants import (
    COL_ADMITTED_CANDIDATES,
    COL_AUGMENTED_CANDIDATES,
    COL_DETECTED_CLAIMS,
    COL_ENTITIES_BY_VALUE,
    COL_FINAL_ENTITIES,
    COL_LATENT_ENTITIES,
    COL_RECONCILED_CANDIDATES,
    COL_TEXT,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.candidates import coalesce_exact_candidates
from anonymizer.engine.detection.result import DetectionFrame, _build_entities_by_value
from anonymizer.engine.errors import AnonymizerWorkflowError
from anonymizer.engine.graph_core.authoring import (
    Datum,
    GraphScope,
    Mention,
    Operation,
    Refusal,
    Requests,
    mention_problem,
    span_problem,
)
from anonymizer.engine.graph_core.ports import MENTIONS, TARGET, OperationIO
from anonymizer.engine.graph_core.public_kernel import GraphRejection, register_kind
from anonymizer.engine.ndd.adapter import FailedRecord
from anonymizer.engine.ndd.backend import per_target
from anonymizer.engine.protection_policy import FailureReason, FailureStep, RepeatHandling
from anonymizer.engine.row_partitioning import cell_text, resolve_source_positions
from anonymizer.engine.schemas import (
    AdmittedCandidate,
    AdmittedCandidates,
    EntitiesByValueSchema,
    EntitiesSchema,
    LatentEntitiesSchema,
    LatentEntitySchema,
)
from anonymizer.engine.spans import Span, Spans
from anonymizer.engine.value_matching import MatchMode, count_values, entity_spans, matcher, plain_outside

RecordId = NewType("RecordId", str)
"""The facade's label for one input record, from its ``_anonymizer_record_id``; it lives within one call."""


@dataclass(frozen=True)
class RowNormalization:
    """One returned row as the detect step reads it: its record id, its kept (collapsed) entities and the facts about
    it. It holds facts, never failure reasons: each route names its own failure from them.

    ``extra_values`` are the reported values the view lists beside the kept spans, as ``(value, labels)``: the
    detector's own pairs and the values of spans the collapse dropped, where they occur outside every kept span; for
    Rewrite, also the value of every span the collapse dropped, even when it occurs only inside a kept span.

    ``reported`` is what the detector reported without a kept span of its own, as ``(value, labels)``: the
    ``extra_values``, then each value of its by-value view that is neither among them nor a kept span's value, wherever
    it occurs. It feeds the detection evidence only; the view and the replacement read ``extra_values``.
    """

    record_id: RecordId
    entities: EntitiesSchema = field(default_factory=EntitiesSchema)
    extra_values: tuple[tuple[str, tuple[str, ...]], ...] = ()
    covered: frozenset[int] = frozenset()  # the positions of the returned entities the collapse drops
    latent: tuple[LatentEntitySchema, ...] = ()  # a missing or malformed latent cell has none
    malformed: bool = False  # its entities payload does not parse
    unspanned: bool = False  # a reported value lies outside every kept span (checked only when ``repeats`` fails)
    straddling: bool = False  # two of its sound kept spans still overlap: after the collapse, they straddle
    reported: tuple[tuple[str, tuple[str, ...]], ...] = ()

    @property
    def rebuilt(self) -> bool:
        """Its entities and by-value cells are rewritten: it lost entities or keeps spans. A row without spans keeps
        the detector's view."""
        return bool(self.covered) or bool(self.entities.entities)


class EvidenceStatus(StrEnum):
    """How the detector answered a target. A target that fails at ``detect`` publishes no evidence."""

    ANSWERED = auto()  # it reported something: a kept span, a value without a span or a latent entry
    ANSWERED_EMPTY = auto()  # it answered and reported nothing


@dataclass(frozen=True)
class DetectionEvidence:
    """What the detector reported for one target beside its mentions: the values without an accepted span
    (``reported``, as ``(value, labels)``), the latent entries and the status. It holds no ``Mention``: the mentions
    are their own output, rebound onto the graph's datum when accepted."""

    reported: tuple[tuple[str, tuple[str, ...]], ...] = ()
    latent: tuple[LatentEntitySchema, ...] = ()
    status: EvidenceStatus = EvidenceStatus.ANSWERED_EMPTY

    @classmethod
    def of(cls, row: RowNormalization) -> DetectionEvidence:
        answered = bool(row.entities.entities or row.reported or row.latent)
        status = EvidenceStatus.ANSWERED if answered else EvidenceStatus.ANSWERED_EMPTY
        return cls(row.reported, row.latent, status)


DETECTION_EVIDENCE = OperationIO("evidence", register_kind("detection-evidence", DetectionEvidence))


@dataclass(frozen=True)
class NormalizedDetection:
    """The detection frame later steps read, each returned row's normalization and the target that owns it."""

    frame: DetectionFrame
    rows: tuple[RowNormalization, ...]
    owners: tuple[Datum, ...]

    def row(self, owner: Datum) -> RowNormalization:
        return self.rows[self.owners.index(owner)]


@dataclass
class DetectState:
    """What the ``detect`` step recorded: the normalized detection, its timing and the detector's failures."""

    normalized: NormalizedDetection | None = None
    elapsed: list[float] = field(default_factory=list)
    failures: list[FailedRecord] = field(default_factory=list)

    @property
    def detection(self) -> NormalizedDetection:
        if self.normalized is None:
            raise AnonymizerWorkflowError("The detect step has not run")
        return self.normalized


def normalize_row(
    datum: Datum, record_id: RecordId, raw: object, listed: object, latent: object, repeats: RepeatHandling
) -> RowNormalization:
    """Parse one returned row (``raw`` entities, ``listed`` by-value view, ``latent`` cell), collapse its spans, check
    the span contract and compute its view's extra pairs. The one builder of ``RowNormalization``.

    Every value the detector reported (its spans' values, collapsed spans included, and its pairs) must lie inside a
    kept span wherever it occurs, unless ``repeats`` is ``"release"``. A span that breaks the contract fails the row
    with its own reason first, so a row is checked for missed repeats only when its spans are sound.
    """
    found = _latent(latent)
    try:  # the parse Replace applies, so a malformed payload fails its record in every mode
        entities = EntitiesSchema.from_raw(raw, strict=True)
    except ValueError:
        return RowNormalization(record_id, latent=found, malformed=True)
    returned = list(entities.entities)  # before the collapse: a dropped span's value counts too
    covered = covered_spans(datum, entities)
    # For Rewrite (``"release"``) a dropped span's value stays in the view, so the disposition and the replacement
    # check still see it: a value to replace that the fold put inside an outer span is caught if the output keeps it.
    # Replace replaces the outer span, which holds the value.
    folded = tuple(
        (e.value, (e.label,))
        for i, e in enumerate(returned)
        if i in covered and e.value and e.label and repeats is RepeatHandling.RELEASE
    )
    if covered:
        entities = EntitiesSchema(entities=[e for i, e in enumerate(entities.entities) if i not in covered])
    accepted = mention_entries(datum, entities)
    sound = not mention_problem(accepted)
    straddling = bool(mention_problem(m for m in accepted if not mention_problem((m,))))
    pairs = _listed_pairs(listed)
    values = [e.value for e in returned] + [value for value, _ in pairs]
    # A returned span that a repeat span (``source="repeat"``, the built-in's missed repeat) contains keeps its value
    # in the view: the Substitute map is asked for every value the detector reported outside its own spans, so a
    # model that maps only an inner value (a card's last four digits) can still complete the map.
    repeats_kept = [e for e in entities.entities if e.source == "repeat"]
    absorbed = tuple(
        (e.value, (e.label,))
        for i, e in enumerate(returned)
        if i in covered
        and e.source != "repeat"
        and e.value
        and e.label
        and any(r.start_position <= e.start_position and e.end_position <= r.end_position for r in repeats_kept)
    )
    extras = _extra_pairs(datum.text, _without_repeats(entities), listed, raw) + absorbed + folded
    unspanned = (
        repeats is not RepeatHandling.RELEASE
        and sound
        and bool(values_outside_spans(datum.text, entities, values, MatchMode.EXACT))
    )
    return RowNormalization(
        record_id,
        entities,
        extras,
        frozenset(covered),
        found,
        unspanned=unspanned,
        straddling=straddling,
        reported=_reported(extras, pairs, entities),
    )


def _reported(
    extras: tuple[tuple[str, tuple[str, ...]], ...], listed: list[tuple[str, list[str]]], kept: EntitiesSchema
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """``extras`` plus each ``listed`` value that is neither among them nor the value of a ``kept`` span."""
    seen = {value for value, _ in extras} | {e.value for e in kept.entities}
    absent: dict[str, list[str]] = {}
    for value, labels in listed:
        if value not in seen:
            merged = absent.setdefault(value, [])
            merged.extend(label for label in labels if label not in merged)
    return extras + tuple((value, tuple(labels)) for value, labels in absent.items())


def normalize_rows(
    frame: pd.DataFrame, datums: Iterable[Datum], record_ids: Iterable[RecordId], repeats: RepeatHandling
) -> list[RowNormalization]:
    """``normalize_row`` over each row of a returned detection ``frame``, owned by ``datums`` and named by
    ``record_ids``."""
    n = len(frame)
    raw_entities = frame.get(COL_FINAL_ENTITIES, repeat({}, n))
    by_value = frame.get(COL_ENTITIES_BY_VALUE, repeat(None, n))
    latent = frame.get(COL_LATENT_ENTITIES, repeat(None, n))
    return [
        normalize_row(datum, record_id, raw, listed, cell, repeats)
        for datum, record_id, raw, listed, cell in zip(datums, record_ids, raw_entities, by_value, latent)
    ]


def _latent(cell: object) -> tuple[LatentEntitySchema, ...]:
    """The latent entries of a latent cell, leniently: a missing or malformed cell has none."""
    if isinstance(cell, LatentEntitiesSchema):
        return tuple(cell.latent_entities)
    if _absent(cell):
        return ()
    try:
        payload = to_python(json.loads(cell) if isinstance(cell, str) else cell)
        return tuple(LatentEntitiesSchema.model_validate(payload).latent_entities)
    except (ValueError, TypeError):
        return ()


def detect_step(
    dataframe: pd.DataFrame,
    detect: Callable[[pd.DataFrame], DetectionFrame],
    state: DetectState,
    *,
    repeats: RepeatHandling = RepeatHandling.RELEASE,
) -> Operation:
    """The ``detect`` operation over ``dataframe``: one ``detect`` call, its outcome recorded in ``state``.

    The seam has already placed every returned row at one distinct input position (``resolve_positions``).

    ``repeats`` says what happens to a reported value that occurs in the text outside every kept span (a missed
    repeat). Replace replaces spans and nothing else, so with ``"fail"`` the row fails with ``unspanned_value``, for
    every detector; the built-in detector spans its own missed repeats before it returns (``repeat_spans``).
    ``"release"`` (Rewrite) leaves it to the by-value view the rewriter reads.
    """

    def run_detection(target: tuple[Datum, ...]) -> list[dict[str, object] | None]:
        started = time.perf_counter()
        result = detect(dataframe)
        state.elapsed.append(time.perf_counter() - started)
        state.failures.extend(result.failed_records)
        positions = resolve_positions(dataframe, result)
        ids = _input_ids(dataframe)
        record_ids = [ids[position] for position in positions]
        _check_carried_ids(result.dataframe, record_ids)
        surviving = [target[position] for position in positions]
        found = normalize_rows(result.dataframe, surviving, record_ids, repeats)
        rebuilt = {i: set(row.covered) for i, row in enumerate(found) if row.rebuilt}  # row -> the entities it loses
        extras = {i: row.extra_values for i, row in enumerate(found)}
        # Later steps read the by-value column for every returned row, so it is added even when no row is rebuilt.
        frame = result.dataframe
        if rebuilt or COL_ENTITIES_BY_VALUE not in frame.columns:
            frame = _with_entities(frame, rebuilt, extras=extras)
        # Written for every returned row, rebuilt or not: the claims the collapse and the view drop still restrict
        # Substitute's identifiers.
        frame = frame.assign(**{COL_DETECTED_CLAIMS: _claims(result.dataframe)})
        # Every returned row carries the input record id at its resolved position: later stages name it by that id.
        if RECORD_ID_COLUMN not in frame.columns:
            frame = frame.assign(**{RECORD_ID_COLUMN: pd.Series(record_ids, index=frame.index, dtype=object)})
        if frame is not result.dataframe:
            result = dataclasses.replace(result, dataframe=frame)
        state.normalized = NormalizedDetection(result, tuple(found), tuple(surviving))
        # A non-mention entry fails the record with ``invalid_output``; a ``Refusal`` with its own reason.
        mentions: list[tuple[object, ...]] = [
            ("malformed",)
            if row.malformed
            else (Refusal(FailureReason.UNSPANNED_VALUE.value),)
            if row.unspanned
            else tuple(mention_entries(d, row.entities))
            for d, row in zip(surviving, found)
        ]
        published: list[dict[str, object]] = [
            {"mentions": entry, "evidence": DetectionEvidence.of(row)} for entry, row in zip(mentions, found)
        ]
        return per_target(published, positions, len(target))

    return Operation.phase_scoped(
        "detect",
        run_detection,
        (TARGET,),
        (MENTIONS, DETECTION_EVIDENCE),
        Requests.opaque(),
    )


def _input_ids(dataframe: pd.DataFrame) -> list[RecordId]:
    """Each input row's record id; the seam attaches the column, so a frame without it is a wiring fault."""
    if RECORD_ID_COLUMN not in dataframe.columns:
        raise AnonymizerWorkflowError(f"The detect step's input has no {RECORD_ID_COLUMN} column")
    return [RecordId(str(i)) for i in dataframe[RECORD_ID_COLUMN]]


def _check_carried_ids(returned: pd.DataFrame, record_ids: list[RecordId]) -> None:
    """A returned frame that carries record ids must carry each placed row's input id."""
    if RECORD_ID_COLUMN in returned.columns and [str(i) for i in returned[RECORD_ID_COLUMN]] != record_ids:
        raise AnonymizerWorkflowError("The detection result's record ids disagree with the rows it is placed at")


def missing(text: object) -> bool:
    return not isinstance(text, str) and bool(pd.isna(text))


def resolve_positions(dataframe: pd.DataFrame, result: DetectionFrame) -> tuple[int, ...]:
    """One distinct input position per returned row: the reported positions, else unique record ids; a result that
    cannot be placed raises ``AnonymizerWorkflowError``."""
    return resolve_source_positions(dataframe, result.dataframe, result.source_positions or None)


def mention_entries(datum: Datum, entities: EntitiesSchema) -> list[Mention | Refusal]:
    """Keep out-of-range detector offsets as row failures before constructing any invalid Span."""
    covered = covered_spans(datum, entities)
    entries: list[Mention | Refusal] = []
    for i, e in sorted(enumerate(entities.entities), key=lambda pair: pair[1].start_position):
        if i in covered:
            continue
        span = Span.in_text(e.start_position, e.end_position, datum.text)
        if span is None:
            entries.append(Refusal("mention_out_of_range"))
        else:
            entries.append(Mention(datum, span, e.label or "", e.value))
    return entries


def accepted_mentions(datum: Datum, entities: EntitiesSchema) -> list[Mention]:
    """Read mentions from a row that already passed the detector span checks."""
    mentions = []
    for entry in mention_entries(datum, entities):
        if isinstance(entry, Refusal):
            raise GraphRejection(entry.reason)
        mentions.append(entry)
    return mentions


def covered_spans(datum: Datum, entities: EntitiesSchema) -> set[int]:
    """The positions of the entities a labelled sound span already covers.

    Only spans that are sound on their own (in range, non-empty, slice equal to the value) are normalised, and only a
    labelled span covers another, since a span without a label gets no replacement. Of identical spans the first
    labelled one in the detector's order is kept, with its label: that order is the only preference a detector
    states, and it is the label Replace applied before spans were checked. A span contained in another gives way to
    the outer one, which protects every character either covers. Everything else, a straddling pair, an unlabelled
    span that would cover another, or any unsound span, is left for acceptance to reject with its reason.
    """
    spans = entities.entities
    sound = [
        i
        for i, e in enumerate(spans)
        if span_problem(datum.text, e.start_position, e.end_position, e.label or "", e.value)
        in ("", "mention_unlabelled")
    ]
    covered: set[int] = set()
    reach = -1  # the furthest end of a labelled sound span starting at or before the current one
    # Outer before inner at the same start; within identical spans, labelled first, then detector order.
    for i in sorted(sound, key=lambda i: (spans[i].start_position, -spans[i].end_position, not spans[i].label, i)):
        if spans[i].end_position <= reach:
            covered.add(i)
        elif spans[i].label:
            reach = spans[i].end_position
    return covered


def fold_detection_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[FailedRecord]]:
    """The detect step's span rule over a detection frame that did not pass the step: a Rewrite runner that overrides
    ``run()`` receives the frame as detected.

    Each row loses the spans ``covered_spans`` drops, so of nested spans the outer labelled one stays, and its
    by-value view is rebuilt as the step rebuilds it (``_with_entities``). A row whose sound spans still overlap (a
    straddling pair) fails at ``detect`` with ``overlapping_output_ownership`` and is left out of the returned frame.
    Other span problems are left as the frame holds them. A row whose entities payload does not parse is left as it
    is."""
    scope = GraphScope()
    texts = frame[COL_TEXT] if COL_TEXT in frame.columns else repeat("", len(frame))
    ids = [RecordId(str(i)) for i in frame[RECORD_ID_COLUMN]]
    datums = [scope.datum(cell_text(text)) for text in texts]
    found = normalize_rows(frame, datums, ids, RepeatHandling.RELEASE)
    straddling = {row for row, check in enumerate(found) if check.straddling}
    covered = {row: set(check.covered) for row, check in enumerate(found) if check.covered and row not in straddling}
    if covered:
        extras = {row: found[row].extra_values for row in covered}
        frame = _with_entities(frame, covered, extras=extras)
    failed = [
        FailedRecord(ids[row], FailureStep.DETECT.value, FailureReason.OVERLAPPING_OUTPUT_OWNERSHIP.value)
        for row in sorted(straddling)
    ]
    if straddling:
        frame = frame.iloc[[row for row in range(len(frame)) if row not in straddling]].reset_index(drop=True)
    return frame, failed


def _with_entities(
    frame: pd.DataFrame,
    covered: dict[int, set[int]],
    extras: dict[int, tuple[tuple[str, tuple[str, ...]], ...]] | None = None,
) -> pd.DataFrame:
    """A copy of ``frame`` whose rows at the positions in ``covered`` lose those entities, with their by-value view
    rebuilt (the column is added when the detector returned none; a row not in ``covered`` keeps its cell).

    The invariant: for each row, every value the detector reports, from a span or a by-value pair, that occurs in the
    row's text is either in the replacement view or fails the row. Nothing reported is dropped silently, and released
    text never holds such a value unflagged. So a rebuilt view is the view of the kept spans plus the row's ``extras``
    (``RowNormalization.extra_values``, computed once by the detect step); this function only renders them.

    A rewritten entities cell keeps its own encoding (a JSON string stays a string) and its own keys. A rebuilt
    by-value cell takes the encoding of the column's first present cell, else of its row's entities cell, so a
    homogeneous column stays homogeneous and the trace can be written to parquet. Seeds do not depend on it: later
    stages encode every seed cell on its own."""
    frame = frame.copy()
    extras = extras or {}
    has_entities = COL_FINAL_ENTITIES in frame.columns
    given = list(frame[COL_FINAL_ENTITIES]) if has_entities else [None] * len(frame)
    final = [_without(raw, covered[row]) if covered.get(row) else raw for row, raw in enumerate(given)]
    if has_entities:
        frame[COL_FINAL_ENTITIES] = final
    by_value = list(frame[COL_ENTITIES_BY_VALUE]) if COL_ENTITIES_BY_VALUE in frame.columns else [None] * len(given)
    sample = next((cell for cell in by_value if not _absent(cell)), None)
    frame[COL_ENTITIES_BY_VALUE] = [
        _encoded_like(
            given[row] if sample is None else sample,
            _union(
                _build_entities_by_value(final[row]),
                extras.get(row, ()),
            ),
        )
        if row in covered
        else raw
        for row, raw in enumerate(by_value)
    ]
    return frame


def _without_repeats(entities: EntitiesSchema) -> EntitiesSchema:
    """The kept spans less the repeat spans (``source="repeat"``): a view's extras are judged against the spans the
    detector found, so a repeated value stays listed as it was before its repeats were spanned."""
    return EntitiesSchema(entities=[e for e in entities.entities if e.source != "repeat"])


def _extra_pairs(
    text: str, kept: EntitiesSchema, listed: object, returned: object
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """The pairs whose value occurs in ``text`` outside every span of ``kept``: those of the detector's view
    ``listed``, then those of the spans it ``returned`` before the collapse, so a collapsed span's value is listed
    wherever no kept span covers it."""
    candidates = unspanned_pairs(listed, text, kept) + unspanned_pairs(_build_entities_by_value(returned), text, kept)
    return tuple((value, tuple(labels)) for value, labels in candidates)


def _union(derived: dict[str, Any], extras: tuple[tuple[str, tuple[str, ...]], ...]) -> dict[str, Any]:
    """``derived`` plus the row's ``extras`` (``RowNormalization.extra_values``), each label once per value."""
    items = {item["value"]: list(item["labels"]) for item in derived["entities_by_value"]}
    for value, labels in extras:
        merged = items.setdefault(value, [])
        merged.extend(label for label in labels if label not in merged)
    return {**derived, "entities_by_value": [{"value": v, "labels": labels} for v, labels in items.items()]}


def unspanned_pairs(listed: object, text: str, entities: EntitiesSchema) -> list[tuple[str, list[str]]]:
    """The pairs of the by-value cell ``listed`` whose value occurs in ``text`` outside every kept span of
    ``entities``, case and accents folded (``MatchMode.FOLDED``): values the detector reported that its spans do not
    protect, listed in the view (a variant spelling is listed, not edited or failed)."""
    outside = values_outside_spans(text, entities, [value for value, _ in _listed_pairs(listed)], MatchMode.FOLDED)
    return [(value, labels) for value, labels in _listed_pairs(listed) if value in outside]


def values_outside_spans(text: str, entities: EntitiesSchema, values: Iterable[str], mode: MatchMode) -> set[str]:
    """The ``values`` with a match in ``text`` that no kept span contains, under the leftover check's own matching
    rule in ``mode`` (``count_values``: whole words; ``MatchMode.EXACT`` for the ``unspanned_value`` failure, so a
    case or accent variant does not fail the row). A match that contains two spans (it covers both) lies outside both.

    A value that rule cannot judge (it builds no matcher for a one-character key in an unspaced script, such as 王)
    fails closed: it is outside when a plain search finds it anywhere no kept span contains."""
    distinct = list(dict.fromkeys(values))
    spans = entity_spans(text, entities.entities)
    rule = matcher(mode)
    judged = {leftover.key: leftover for leftover in count_values(text, spans, "", distinct, mode=mode)}
    detected = Spans(span for span, _ in spans if span is not None)
    outside = set()
    for value in distinct:
        leftover = judged.get(rule.key(value))
        if leftover is not None and leftover.undetected_spans:
            outside.add(value)
        elif leftover is None and plain_outside(value, text, detected):
            outside.add(value)
    return outside


def _claims(frame: pd.DataFrame) -> list[dict[str, list[dict[str, object]]]]:
    """Each row's claims as the detector returned them, before any span is dropped (``COL_DETECTED_CLAIMS``): its
    spans' value, label and offsets, and its by-value pairs. A malformed entities cell has no spans. On the built-in
    detector, the admitted candidates that reconciling overlaps discarded (``_discarded``) go under ``"discarded"`` as
    by-value pairs, only when there are any: they are not spans the detector returned, and add no composed name."""
    n = len(frame)
    cells = zip(frame.get(COL_FINAL_ENTITIES, repeat({}, n)), frame.get(COL_ENTITIES_BY_VALUE, repeat(None, n)))
    claims: list[dict[str, list[dict[str, object]]]] = []
    for (raw, listed), discarded in zip(cells, _discarded(frame)):
        cell: dict[str, list[dict[str, object]]] = {
            "entities": [
                {"value": e.value, "label": e.label, "start_position": e.start_position, "end_position": e.end_position}
                for e in _parsed_entities(raw)
            ],
            "entities_by_value": [{"value": value, "labels": labels} for value, labels in _listed_pairs(listed)],
        }
        if discarded:
            cell["discarded"] = discarded
        claims.append(cell)
    return claims


def _discarded(frame: pd.DataFrame) -> list[list[dict[str, object]]]:
    """Per row, the built-in detector's admitted candidates (seed and augmented, coalesced as the merge coalesces them)
    that reconciling overlaps discarded, as by-value pairs. Read from the columns the detection frame already carries;
    a row without them, or with one that does not parse, has none. A candidate the validator dropped was never
    admitted, so it is not here."""
    n = len(frame)
    if not all(c in frame.columns for c in (COL_ADMITTED_CANDIDATES, COL_AUGMENTED_CANDIDATES)):
        return [[] for _ in range(n)]
    if COL_RECONCILED_CANDIDATES not in frame.columns:
        return [[] for _ in range(n)]
    out: list[list[dict[str, object]]] = []
    for seed, augmented, reconciled in zip(
        frame[COL_ADMITTED_CANDIDATES], frame[COL_AUGMENTED_CANDIDATES], frame[COL_RECONCILED_CANDIDATES]
    ):
        admitted, kept = _candidates(seed) + _candidates(augmented), _candidates(reconciled)
        try:
            coalesced = coalesce_exact_candidates(admitted)
        except ValueError:
            coalesced = ()
        held = {_candidate_key(c) for c in kept}
        pairs = {(c.value, c.label): None for c in coalesced if _candidate_key(c) not in held}
        out.append([{"value": value, "labels": [label]} for value, label in pairs])
    return out


def _candidates(cell: object) -> tuple[AdmittedCandidate, ...]:
    if _absent(cell):
        return ()
    try:
        return AdmittedCandidates.model_validate(
            to_python(json.loads(cell) if isinstance(cell, str) else cell)
        ).candidates
    except (ValueError, TypeError):
        return ()


def _candidate_key(candidate: AdmittedCandidate) -> tuple[str, str, int, int]:
    return (candidate.value, candidate.label, candidate.start_position, candidate.end_position)


def dropped_claims(frame: pd.DataFrame) -> list[dict[str, list[dict[str, object]]]]:
    """The claims (``COL_DETECTED_CLAIMS``) of returned rows dropped before the detect step, one per row of ``frame``:
    rows whose entity payload is malformed or whose spans are unsound. Each entry of the entities and by-value cells is
    read on its own, so one unusable entry does not hide the rest. An entry with a string value and a usable label (a
    non-empty string) is a by-value pair under that label; one whose own label is unusable (None, missing or ``""``)
    goes under ``"unlabelled"``, where it counts when its value has two or more words or an ID-like token. The cells'
    offsets are not trusted, so the row has no spans: it adds no composed name. The raw cells are never passed on."""
    n = len(frame)
    cells = zip(frame.get(COL_FINAL_ENTITIES, repeat(None, n)), frame.get(COL_ENTITIES_BY_VALUE, repeat(None, n)))
    claims: list[dict[str, list[dict[str, object]]]] = []
    for raw, listed in cells:
        pairs: list[dict[str, object]] = []
        unlabelled: list[dict[str, object]] = []
        for entry in _entries(raw, "entities"):
            value, label = entry.get("value"), entry.get("label")
            if isinstance(value, str) and value:
                if isinstance(label, str) and label:
                    pairs.append({"value": value, "labels": [label]})
                else:
                    unlabelled.append({"value": value})
        for entry in _entries(listed, "entities_by_value", "entities"):
            value, labels = entry.get("value"), entry.get("labels")
            if isinstance(value, str) and value:
                usable = [lab for lab in labels if isinstance(lab, str) and lab] if isinstance(labels, list) else []
                if usable:
                    pairs.append({"value": value, "labels": usable})
                else:
                    unlabelled.append({"value": value})
        cell: dict[str, list[dict[str, object]]] = {"entities": [], "entities_by_value": pairs}
        if unlabelled:
            cell["unlabelled"] = unlabelled
        claims.append(cell)
    return claims


def _entries(cell: object, key: str, fallback: str | None = None) -> list[dict[str, Any]]:
    """The dict entries of ``cell``'s list under ``key`` (or ``fallback``), whatever else the cell holds; none for a
    cell that is not such a payload."""
    if _absent(cell):
        return []
    try:
        payload = to_python(json.loads(cell) if isinstance(cell, str) else cell)
    except (ValueError, TypeError):
        return []
    if not isinstance(payload, dict):
        return []
    items = payload.get(key)
    if items is None and fallback is not None:
        items = payload.get(fallback)
    return [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []


def _parsed_entities(raw: object) -> list[Any]:
    if _absent(raw):
        return []
    try:
        return list(EntitiesSchema.from_raw(raw).entities)
    except ValueError:
        return []


def _listed_pairs(listed: object) -> list[tuple[str, list[str]]]:
    if _absent(listed):
        return []
    return [
        (item.value, list(item.labels))
        for item in EntitiesByValueSchema.from_raw(listed).entities_by_value
        if item.value
    ]


def _without(raw: object, covered: set[int]) -> object:
    """The entities payload ``raw`` less the entities at ``covered``, every other key as the detector wrote it."""
    payload = cast(dict[str, Any], to_python(json.loads(raw) if isinstance(raw, str) else raw))
    entities = payload["entities"]
    if not isinstance(entities, list):  # a wrapped model or another shape ``from_raw`` reads: use what it read
        entities = [e.model_dump(mode="json") for e in EntitiesSchema.from_raw(raw).entities]
    return _encoded_like(raw, {**payload, "entities": [e for i, e in enumerate(entities) if i not in covered]})


def _encoded_like(raw: object, payload: dict[str, Any]) -> object:
    return json.dumps(payload, ensure_ascii=False) if isinstance(raw, str) else payload


def _absent(cell: object) -> bool:
    return cell is None or cell is pd.NA or (isinstance(cell, float) and cell != cell)
