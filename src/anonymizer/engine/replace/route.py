# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Redact, Annotate, Hash and Substitute facade routes on the graph kernel.

Each row lowers to one target datum whose exact, non-overlapping entity spans are its mentions. A row is a transform
(``replace``: the 0.4.0 per-row replacement) followed by a verifier (``verify-patches``: one patch per accepted
mention, checked by source-plus-patches reconstruction). Except under Annotate, a second verifier
(``verify-no-original``) reports the non-required check ``no_detected_value_added`` as an advisory, and a third
(``verify-undetected-kept``) the advisory ``undetected_value_kept``. Substitute adds a fourth
(``verify-placeholder-in-text``), the advisory ``placeholder_in_text``, read from the placeholders its map step placed.
The legacy DataFrame projection derives from the
canonical result without rerunning work; Annotate output is an annotation result and is never Protected.

Substitute runs as one invocation. Its phase-scoped ``substitute-map`` step makes one ``LlmReplaceWorkflow`` call
over the whole frame (DataDesigner batches it) and returns each row's replacement map; a row DataDesigner dropped gets
no map and fails at that step. ``replace`` then reads the map from its ``replacement_map`` input, and the patch verifier
runs per row.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from functools import partial
from itertools import repeat
from typing import Any

import pandas as pd

from anonymizer.config.replace_strategies import Annotate, LocalReplaceMethod, Substitute
from anonymizer.engine.constants import (
    COL_DETECTED_CLAIMS,
    COL_ENTITIES_BY_VALUE,
    COL_FINAL_ENTITIES,
    COL_PLACEHOLDER_IN_TEXT,
    COL_REPLACED_TEXT,
    COL_REPLACEMENT_APPLICATION,
    COL_REPLACEMENT_MAP,
    COL_REPLACEMENT_MAP_SOURCE,
    COL_TEXT,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.detect_step import DetectState, accepted_mentions, detect_step, dropped_claims, missing
from anonymizer.engine.detection.result import DetectionFrame
from anonymizer.engine.edits import Edit, Edits
from anonymizer.engine.errors import AnonymizerWorkflowError
from anonymizer.engine.graph_core.authoring import (
    Assessment,
    Assessor,
    Datum,
    GraphScope,
    Limits,
    Mention,
    Operation,
    ProtectionGraph,
    Requests,
    Workflow,
)
from anonymizer.engine.graph_core.execution import ProtectionResult
from anonymizer.engine.graph_core.ports import DECISIONS, MENTIONS, SESSION, SOURCE, TARGET, TEXT, OperationIO, Ports
from anonymizer.engine.graph_core.public_kernel import register_kind
from anonymizer.engine.graph_core.session import Decision, Session, SessionView
from anonymizer.engine.ndd.adapter import FailedRecord
from anonymizer.engine.ndd.backend import (
    call_on_empty_input,
    per_target,
    register_plain_kind,
    run_invocation,
)
from anonymizer.engine.protection_policy import FailureReason, FailureStep, ReviewFlag, missed_repeat
from anonymizer.engine.replace.inserted_labels import LabelRule, label_rule, label_spans
from anonymizer.engine.replace.llm_replace_workflow import (
    REPLACEMENT_MAP_SOURCE_LLM,
    LlmReplaceResult,
    LlmReplaceWorkflow,
    _call_identifiers,
    answered_positions,
    placeholder_in_text,
)
from anonymizer.engine.replace.replace_runner import ReplacementResult, _drop_malformed_entities
from anonymizer.engine.replace.strategies import (
    _build_local_replacement_map,
    _parse_replacements,
    apply_replacements_to_spans,
)
from anonymizer.engine.row_partitioning import cell_text, resolve_source_positions
from anonymizer.engine.schemas import EntitiesByValueSchema, EntitiesSchema, EntitySchema
from anonymizer.engine.value_matching import Leftover, MatchMode, count_values, format_cause
from anonymizer.logging import ProgressTracker
from anonymizer.measurement import record_stage

logger = logging.getLogger("anonymizer")

REPLACEMENT_MAP = OperationIO("replacement_map", register_plain_kind("replacement-map"))
REPLACEMENT_APPLICATION = OperationIO("application", register_plain_kind("replacement-application"))
# The placeholders the Substitute map step placed in a row's map: the one record ``placeholder_in_text`` reads.
# None when the map workflow kept no such record: the advisory then could not assess.
PLACEHOLDERS = OperationIO(
    "placeholders",
    register_kind(
        "placed-placeholders",
        object,
        lambda v: v is None or (isinstance(v, tuple) and all(isinstance(p, str) for p in v)),
    ),
)


def run_local_route(
    dataframe: pd.DataFrame,
    *,
    strategy: LocalReplaceMethod,
    text_column: str = COL_TEXT,
    entities_column: str = COL_FINAL_ENTITIES,
) -> pd.DataFrame:
    """Run one local strategy over every row as one graph invocation and project the 0.4.0 columns."""
    output_df = dataframe.copy()
    tracker = ProgressTracker(total=len(output_df), label="Replacement")

    def build_map(position: int, entities: EntitiesSchema) -> dict[str, Any]:
        tracker.record_success()
        return _build_local_replacement_map(entities=entities, strategy=strategy)

    graph = _lower(output_df, text_column, entities_column)
    result = _protect_rows(
        graph,
        type(strategy).__name__.lower(),
        build_map,
        isinstance(strategy, Annotate),
        label_rule=label_rule(strategy),
    )
    output_df[COL_REPLACEMENT_MAP] = [result.value(d, REPLACEMENT_MAP) for d in graph.targets]
    _log_stats(output_df[COL_REPLACEMENT_MAP])
    output_df[COL_REPLACED_TEXT] = [result.value(d) for d in graph.targets]
    output_df[COL_REPLACEMENT_APPLICATION] = [result.value(d, REPLACEMENT_APPLICATION) for d in graph.targets]
    tracker.log_final()
    return output_df


def run_substitute_route(
    dataframe: pd.DataFrame,
    *,
    llm_workflow: LlmReplaceWorkflow,
    replace_method: Substitute,
    map_arguments: dict[str, Any],
    session: Session | None = None,
    positions: Sequence[int] | None = None,
    dropped: Sequence[DroppedRow] = (),
) -> ReplacementResult:
    """Run Substitute as one invocation: the whole-frame LLM map step, then ``replace`` and the verifier per row.

    ``positions`` are ``dataframe``'s rows' input positions (its order by default) and ``dropped`` the rows dropped
    from the input before it (``dropped_rows``): they are never offered but restrict the call's substitutes."""
    failures: list[FailedRecord] = []
    placeholders: Counter[str] = Counter()
    at = list(range(len(dataframe))) if positions is None else list(positions)
    every = [True] * len(dataframe)
    map_step = _substitute_map_step(
        llm_workflow,
        replace_method,
        map_arguments,
        failures,
        lambda target: (dataframe, target),
        placeholders,
        lambda target: _call_inventory(dataframe, at, every, dropped),
    )
    graph = _lower(dataframe, COL_TEXT, COL_FINAL_ENTITIES)
    result = _protect_rows(
        graph, "substitute", None, False, map_step, session=session, label_rule=label_rule(Substitute())
    )
    kept = [position for position, target in enumerate(graph.targets) if result.outcome(target).available]
    output_df = dataframe.iloc[kept].reset_index(drop=True)
    targets = [graph.targets[position] for position in kept]
    output_df[COL_REPLACEMENT_MAP] = [result.value(d, REPLACEMENT_MAP) for d in targets]
    output_df[COL_REPLACEMENT_MAP_SOURCE] = REPLACEMENT_MAP_SOURCE_LLM
    output_df[COL_REPLACED_TEXT] = [result.value(d) for d in targets]
    output_df[COL_REPLACEMENT_APPLICATION] = [result.value(d, REPLACEMENT_APPLICATION) for d in targets]
    _flag_placeholders(output_df)
    return ReplacementResult(
        output_df, failures, session_changes=result.session_changes, placeholder_counts=dict(placeholders)
    )


def _flag_placeholders(output_df: pd.DataFrame) -> None:
    """Set ``placeholder_in_text`` on every Substitute output row: whether its replaced text keeps a placeholder of its
    own map. It flags the row and the row stays met. Every Substitute route calls it once."""
    output_df[COL_PLACEHOLDER_IN_TEXT] = [
        placeholder_in_text(str(text), rmap)
        for text, rmap in zip(output_df[COL_REPLACED_TEXT], output_df[COL_REPLACEMENT_MAP])
    ]


def _unrepeated(
    result: LlmReplaceResult,
) -> tuple[pd.DataFrame, Sequence[tuple[Decision, ...]], Sequence[tuple[str, ...]] | None]:
    """``result``'s rows, decisions and placed placeholders less every row whose record id repeats, when rows are
    placed by id: such a row cannot be told from its copy, so its record gets no map and fails as unanswered."""
    frame = result.dataframe
    if result.source_positions is not None or RECORD_ID_COLUMN not in frame.columns:
        return frame, result.decisions, result.placeholders
    ids = frame[RECORD_ID_COLUMN].astype(str).tolist()
    counts = Counter(ids)
    keep = [row for row, record_id in enumerate(ids) if counts[record_id] == 1]
    if len(keep) == len(ids):
        return frame, result.decisions, result.placeholders
    decisions = [result.decisions[row] for row in keep] if result.decisions else ()
    placeholders = None if result.placeholders is None else [result.placeholders[row] for row in keep]
    return frame.iloc[keep].reset_index(drop=True), decisions, placeholders


def _unanswered(
    source: pd.DataFrame, due: set[int], positions: Sequence[int], failed: list[FailedRecord]
) -> list[FailedRecord]:
    """A ``dropped_output`` failure at the map step for each ``source`` record at a ``due`` position that no placed
    row answers and no failure names."""
    if RECORD_ID_COLUMN not in source.columns:
        return []
    ids = [str(i) for i in source[RECORD_ID_COLUMN]]
    named = {f.record_id for f in failed} | {ids[p] for p in positions}
    return [
        FailedRecord(ids[p], FailureStep.SUBSTITUTE_MAP, FailureReason.DROPPED_OUTPUT)
        for p in sorted(due)
        if ids[p] not in named
    ]


def _substitute_map_step(
    llm_workflow: LlmReplaceWorkflow,
    replace_method: Substitute,
    map_arguments: dict[str, Any],
    failures: list[FailedRecord],
    frame: Callable[[tuple[Datum, ...]], tuple[pd.DataFrame, Sequence[Datum]]],
    placeholders: Counter[str],
    inventory: Callable[[tuple[Datum, ...]], tuple[str, ...]] | None = None,
) -> Operation:
    """One ``generate_validated_maps`` call over ``frame(target)``'s frame and the target each of its rows belongs to.

    ``inventory(target)`` is the call's identifiers (``_call_inventory``): rows withheld or dropped before this step
    are never offered, but they still restrict the call's substitutes. Under a stable Session, each row's decisions go
    out on its target's ``decisions`` output. Each row's placed placeholders (``LlmReplaceResult.placeholders``) go out
    on its ``placeholders`` output."""

    def generate_maps(target: tuple[Datum, ...], session: tuple[SessionView, ...]) -> list[dict[str, Any] | None]:
        source, owners = frame(target)
        if session and session[0].mode.stable_replacements:
            # The fold reads rows in order and the first spelling of a value fixes its casing, so a stable Session
            # sees the rows in target order, whatever order the detector returned them in.
            order = {datum: i for i, datum in enumerate(target)}
            rows = sorted(range(len(owners)), key=lambda row: order[owners[row]])
            source, owners = source.iloc[rows], [owners[row] for row in rows]
        # Only a stable view is passed: without one, an override with the signature before ``session`` is called
        # exactly as before. ``consistency="session"`` arrives as that view, which the Anonymizer resolves in
        # preflight, so the fold reads no public consistency value.
        stable: dict[str, Any] = {"session": session[0]} if session and session[0].mode.stable_replacements else {}
        if inventory is not None and _stock_maps(llm_workflow):  # an override keeps its old call
            stable["identifiers"] = inventory(target)
        # The map workflow gets a copy: rows are placed by id against ``source``, which it cannot reorder or drop.
        result = llm_workflow.generate_validated_maps(
            source.copy(),
            instructions=replace_method.instructions,
            **stable,
            **map_arguments,
        )
        failures.extend(result.failed_records)
        placeholders.update(result.placeholder_counts)
        returned, decisions, placed = _unrepeated(result)
        positions = resolve_source_positions(source, returned, result.source_positions)
        due = answered_positions(source, map_arguments.get("preview_num_records"))  # a preview answers its first rows
        failures.extend(_unanswered(source, due, positions, result.failed_records))
        maps = returned[COL_REPLACEMENT_MAP] if COL_REPLACEMENT_MAP in returned.columns else repeat({}, len(positions))
        decisions = decisions or repeat((), len(positions))
        # Without a record of one per returned row, no row's advisory can be assessed.
        placed = placed if placed is not None and len(placed) == len(positions) else [None] * len(positions)
        entries = [
            {
                "replacement_map": {"replacements": [dict(vars(r)) for r in _parse_replacements(rmap)]},
                "decisions": d,
                "placeholders": p,
            }
            for rmap, d, p in zip(maps, decisions, placed)
        ]
        by_owner = dict(zip(owners, per_target(entries, positions, len(owners))))
        return [by_owner.get(datum) for datum in target]

    return Operation.phase_scoped(
        "substitute-map",
        generate_maps,
        (TARGET, SESSION),
        (REPLACEMENT_MAP, DECISIONS, PLACEHOLDERS),
        Requests.opaque(),
    )


def run_replace_pipeline(
    dataframe: pd.DataFrame,
    *,
    detect: Callable[[pd.DataFrame], DetectionFrame],
    replace_method: LocalReplaceMethod | Substitute,
    llm_workflow: LlmReplaceWorkflow | None,
    map_arguments: dict[str, Any],
    session: Session | None = None,
) -> ReplacementResult:
    """Run ``detect``, the Substitute map step and the per-target replace and verify as one invocation.

    A row the detector drops fails at ``detect`` and blocks the later steps. Output rows are the detection frame's
    rows for the targets that reached the end; a row that fails at a step for any reason other than missing output
    (which that step's workflow already reports) is returned as a failed record naming the step and the reason.
    """
    scope = GraphScope()
    graph = ProtectionGraph(scope, tuple(scope.datum(cell_text(text)) for text in dataframe[COL_TEXT]))
    state = DetectState()
    failures, elapsed = state.failures, state.elapsed
    malformed: list[FailedRecord] = []
    dropped: list[DroppedRow] = []
    placeholders: Counter[str] = Counter()

    def detect_replaceable(frame: pd.DataFrame) -> DetectionFrame:
        """``detect``, less the rows whose entity payload is malformed; those fail at ``replace`` and their claims are
        kept in ``dropped``."""
        result = detect(frame)
        returned = result.dataframe.reset_index(drop=True)
        kept, failed = _drop_malformed_entities(returned)
        if not failed:
            return result
        malformed.extend(failed)
        dropped.extend(dropped_rows(frame, returned, result.source_positions or None, kept.index))
        positions = result.source_positions and tuple(result.source_positions[i] for i in kept.index)
        return dataclasses.replace(result, dataframe=kept.reset_index(drop=True), source_positions=positions)

    detect_op = detect_step(dataframe, detect_replaceable, state, repeats=missed_repeat("replace"))
    position_of = {datum: position for position, datum in enumerate(graph.targets)}
    tracker = ProgressTracker(total=len(graph.targets), label="Replacement")
    map_step = build_map = None
    if isinstance(replace_method, Substitute):
        if llm_workflow is None:
            raise ValueError("Substitute requires an llm_workflow, but none was provided.")
        map_step = _substitute_map_step(
            llm_workflow,
            replace_method,
            map_arguments,
            failures,
            lambda target: _ready_rows(state.detection.frame.dataframe, state.detection.owners, target),
            placeholders,
            lambda target: _call_inventory(
                state.detection.frame.dataframe,
                [position_of[owner] for owner in state.detection.owners],
                _ready_mask(state.detection.owners, target),
                dropped,
            ),
        )
    else:

        def build_map(position: int, entities: EntitiesSchema) -> dict[str, Any]:
            tracker.record_success()
            return _build_local_replacement_map(entities=entities, strategy=replace_method)

    started = time.perf_counter()
    result = _protect_rows(
        graph,
        type(replace_method).__name__.lower(),
        build_map,
        isinstance(replace_method, Annotate),
        map_step,
        detect_op,
        session,
        label_rule=label_rule(replace_method),
    )
    replace_elapsed = time.perf_counter() - started - sum(elapsed)  # detection records its own stage
    failures.extend(malformed)
    call_on_empty_input(graph, detect_op)
    targets = [d for d in graph.targets if result.outcome(d).available]
    available = set(targets)
    detection = state.detection
    row_of = {datum: row for row, datum in enumerate(detection.owners)}
    frame = detection.frame.dataframe
    # A returned row with no output is a failed record; ``missing_output`` rows were reported by their own step.
    for a in result.attempts:
        if a.status == "failed" and a.reason != "missing_output" and a.target in row_of and a.target not in available:
            failures.append(FailedRecord(detection.rows[row_of[a.target]].record_id, a.operation, a.reason))
    output_df = frame.iloc[[row_of[d] for d in targets]].reset_index(drop=True)
    output_df[COL_REPLACEMENT_MAP] = [result.value(d, REPLACEMENT_MAP) for d in targets]
    if map_step:
        output_df[COL_REPLACEMENT_MAP_SOURCE] = REPLACEMENT_MAP_SOURCE_LLM
    else:
        _log_stats(output_df[COL_REPLACEMENT_MAP])
    shown = output_df[COL_TEXT] if COL_TEXT in output_df.columns else repeat("", len(targets))
    # A row whose detected text is missing keeps the detection frame's own stringification (``<NA>`` for ``pd.NA``).
    output_df[COL_REPLACED_TEXT] = [str(text) if missing(text) else result.value(d) for d, text in zip(targets, shown)]
    output_df[COL_REPLACEMENT_APPLICATION] = [result.value(d, REPLACEMENT_APPLICATION) for d in targets]
    if map_step:  # only Substitute mints placeholders
        _flag_placeholders(output_df)
    tracker.log_final()
    record_stage(
        "ReplacementWorkflow.run",
        elapsed_sec=replace_elapsed,
        strategy=type(replace_method).__name__,
        input_row_count=len(frame),
        output_row_count=len(output_df),
        failed_record_count=len(failures) - len(detection.frame.failed_records),
    )
    outcomes = tuple(result.outcome(d) for d in targets)
    return ReplacementResult(
        dataframe=output_df,
        failed_records=failures,
        detection=detection.frame,
        detection_elapsed=elapsed[0],
        outcomes=outcomes,
        session_changes=result.session_changes,
        placeholder_counts=dict(placeholders),
        advisory_checks=declared_advisory_checks(result.prepared.workflow),
    )


def _ready_rows(
    frame: pd.DataFrame, owners: Sequence[Datum], target: tuple[Datum, ...]
) -> tuple[pd.DataFrame, list[Datum]]:
    """``frame``'s rows (index kept) and their owners, for the owners in ``target``; rows that failed earlier drop."""
    ready = set(target)
    rows = [row for row, owner in enumerate(owners) if owner in ready]
    return frame.iloc[rows], [owners[row] for row in rows]


def _stock_maps(llm_workflow: LlmReplaceWorkflow) -> bool:
    """Whether ``llm_workflow.generate_validated_maps`` is the stock method bound to ``llm_workflow``: only that one is
    known to take ``identifiers``. An override written before it existed is called as before."""
    method = llm_workflow.generate_validated_maps
    return (
        getattr(method, "__func__", None) is LlmReplaceWorkflow.generate_validated_maps
        and getattr(method, "__self__", None) is llm_workflow
    )


# A row dropped from the input before the detect step: its input position, its text and its claims (``dropped_claims``).
DroppedRow = tuple[int, object, dict[str, list[dict[str, object]]]]


def dropped_rows(
    source: pd.DataFrame, returned: pd.DataFrame, positions: tuple[int, ...] | None, kept: Iterable[object]
) -> list[DroppedRow]:
    """The rows of ``returned`` (detection's output for ``source``) outside ``kept`` (index labels), each with its input
    position, text and claims. A result that cannot be placed puts them after every input row: the detect step then
    fails the call anyway."""
    returned = returned.reset_index(drop=True)
    keep = set(kept)
    gone = [row for row in range(len(returned)) if row not in keep]
    if not gone:
        return []
    try:
        placed: Sequence[int] = resolve_source_positions(source, returned, positions)
    except AnonymizerWorkflowError:
        placed = range(len(source), len(source) + len(returned))
    rows = returned.iloc[gone]
    texts = list(rows[COL_TEXT]) if COL_TEXT in rows.columns else [source[COL_TEXT].iloc[placed[row]] for row in gone]
    return [(placed[row], text, claims) for row, text, claims in zip(gone, texts, dropped_claims(rows))]


def _ready_mask(owners: Sequence[Datum], target: tuple[Datum, ...]) -> list[bool]:
    """Whether each of ``owners`` is in ``target``, with ``target``'s set built once: linear in the call's Records."""
    ready = set(target)
    return [owner in ready for owner in owners]


def _call_inventory(
    frame: pd.DataFrame, positions: Sequence[int], ready: Sequence[bool], dropped: Sequence[DroppedRow]
) -> tuple[str, ...]:
    """The call's identifiers, built once by ``_call_identifiers`` over every row detection returned, in input order:
    ``frame``'s rows at ``positions`` and the ``dropped`` rows. A ``ready`` row adds its by-value view, its claims
    (``COL_DETECTED_CLAIMS``) and composed names; a row withheld before the map step adds its claims and composed names;
    a dropped row its claims only, never its raw cells. A record absent from the detector's output contributes nothing.
    """
    n = len(frame)
    texts = frame[COL_TEXT] if COL_TEXT in frame.columns else repeat("", n)
    finals = frame[COL_FINAL_ENTITIES] if COL_FINAL_ENTITIES in frame.columns else repeat(None, n)
    claims = frame[COL_DETECTED_CLAIMS] if COL_DETECTED_CLAIMS in frame.columns else repeat(None, n)
    views = frame[COL_ENTITIES_BY_VALUE] if COL_ENTITIES_BY_VALUE in frame.columns else repeat(None, n)
    rows = [
        (position, text, final, claim, view if is_ready else None)
        for position, text, final, claim, view, is_ready in zip(positions, texts, finals, claims, views, ready)
    ]
    rows += [(position, text, None, claim, None) for position, text, claim in dropped]
    rows.sort(key=lambda row: row[0])
    inventory = pd.DataFrame(
        {
            COL_TEXT: [row[1] for row in rows],
            COL_FINAL_ENTITIES: [row[2] for row in rows],
            COL_DETECTED_CLAIMS: [row[3] for row in rows],
        },
        dtype=object,
    )
    return _call_identifiers(inventory, [EntitiesByValueSchema.from_raw(row[4]) for row in rows])


def _lower(dataframe: pd.DataFrame, text_column: str, entities_column: str) -> ProtectionGraph:
    """One target per row (``cell_text(text)``) with its accepted entity spans as mentions."""
    n = len(dataframe)
    texts = dataframe[text_column] if text_column in dataframe.columns else repeat("", n)
    raw_entities = dataframe[entities_column] if entities_column in dataframe.columns else repeat({}, n)
    scope = GraphScope()
    targets: list[Datum] = []
    mentions: list[Mention] = []
    for text, raw in zip(texts, raw_entities):
        targets.append(datum := scope.datum(cell_text(text)))
        mentions.extend(accepted_mentions(datum, EntitiesSchema.from_raw(raw, strict=True)))
    return ProtectionGraph(scope, tuple(targets), tuple(mentions))


def _protect_rows(
    graph: ProtectionGraph,
    name: str,
    build_map: Callable[[int, EntitiesSchema], dict[str, Any]] | None,
    annotate: bool,
    map_step: Operation | None = None,
    detect_op: Operation | None = None,
    session: Session | None = None,
    *,
    label_rule: LabelRule | None = None,
) -> ProtectionResult:
    """Run ``replace`` then the patch verifier over every lowered row.

    ``replace`` applies the row's accepted ``mentions``. Each row's map comes from ``map_step``'s
    ``replacement_map`` input when there is one, else from ``build_map`` over those mentions; ``detect_op``, when
    given, runs first and supplies the mentions the graph does not declare. ``session`` goes to ``prepare`` and
    ``protect``; under a stable one, a local ``build_map`` decides nothing, so ``replace`` returns no decisions.
    ``label_rule`` names the patches whose label spelling the added-value advisories skip (``label_spans``); without
    it nothing is skipped.
    """
    positions = {target: position for position, target in enumerate(graph.targets)}
    local_under_session = map_step is None and session is not None and session.mode.stable_replacements

    def replace(
        text: str, target: Datum, mentions: tuple[Mention, ...], replacement_map: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        entities = EntitiesSchema(
            entities=[
                EntitySchema(value=m.text or "", label=m.label, start_position=m.span.start, end_position=m.span.end)
                for m in mentions
            ]
        )
        if map_step is None:
            assert build_map is not None, "a workflow without a map step needs build_map"
            rmap = build_map(positions[target], entities)
        else:
            rmap = replacement_map
        replaced, application = apply_replacements_to_spans(
            text=text, entities=entities, replacements=_parse_replacements(rmap), allow_value_fallback=True
        )
        out = {"text": replaced, "replacement_map": rmap, "application": application.to_metrics()}
        return {**out, "decisions": ()} if local_under_session else out

    replace_outputs: Ports = (TEXT, REPLACEMENT_MAP, REPLACEMENT_APPLICATION)
    if local_under_session:
        replace_outputs += (DECISIONS,)
    replace_inputs: Ports = (TEXT, TARGET, MENTIONS)
    if map_step is not None:
        replace_inputs += (REPLACEMENT_MAP,)
    operations = (
        Operation(
            "replace",
            replace,
            replace_inputs,
            replace_outputs,
        ),
        Operation.verifier(
            "verify-patches",
            _verify_patches,
            (
                TEXT,
                SOURCE,
                MENTIONS,
                REPLACEMENT_MAP,
                REPLACEMENT_APPLICATION,
            ),
            checks=("replacements_applied",),
            subject=(TEXT,),
        ),
    )
    if not annotate:  # Annotate keeps each original inside its label by design
        no_original = Operation.verifier(
            "verify-no-original",
            partial(_verify_no_original, rule=label_rule),
            (
                TEXT,
                SOURCE,
                MENTIONS,
                REPLACEMENT_MAP,
            ),
            checks=("no_detected_value_added",),
            subject=(TEXT,),
        )
        kept = Operation.verifier(
            "verify-undetected-kept",
            partial(_verify_undetected_kept, rule=label_rule),
            (
                TEXT,
                SOURCE,
                MENTIONS,
                REPLACEMENT_MAP,
            ),
            checks=(ReviewFlag.UNDETECTED_VALUE_KEPT.value,),
            subject=(TEXT,),
        )
        operations = (*operations, no_original, kept)
    if map_step is not None:  # only Substitute mints placeholders
        placeholder = Operation.verifier(
            "verify-placeholder-in-text",
            _verify_placeholder_in_text,
            (
                TEXT,
                SOURCE,
                MENTIONS,
                REPLACEMENT_MAP,
                PLACEHOLDERS,
            ),
            checks=(ReviewFlag.PLACEHOLDER_IN_TEXT.value,),
            subject=(TEXT,),
        )
        operations = (*operations, placeholder)
    operations = (*(s for s in (detect_op, map_step) if s is not None), *operations)
    release = "annotation" if annotate else "protected"
    workflow = Workflow(name, operations, release=release, requires=("replacements_applied",))
    # The facade admits the workload it was given, as 0.4.0 did: its limits are sized to the input.
    limits = Limits(
        max_operations=len(operations),
        max_targets=len(graph.targets),
        max_mentions=sum(len(d.text) for d in graph.targets),
        max_context_items=0,
    )
    return run_invocation(graph, workflow, limits, session=session)


def _verify_patches(
    text: str,
    source: str,
    mentions: tuple[Mention, ...],
    replacement_map: dict,
    application: dict,
    assess: Assessor,
) -> Assessment:
    """Reconstruct source-plus-patches, one patch per accepted mention, and compare with the candidate."""
    patches = _patches(source, mentions, replacement_map)
    if any(synthetic is None for synthetic in patches):
        return assess(False, "unpatched_mention")
    # The kernel admits only in-range mentions that do not overlap, so these edits always stand together.
    edits = Edits(source, (Edit(m.span, p, m.label) for m, p in zip(mentions, patches) if p is not None))
    satisfied = edits.apply() == text and application.get("skipped_span_count") == 0
    return assess(satisfied, "" if satisfied else "reconstruction_mismatch")


def _patches(source: str, mentions: tuple[Mention, ...], replacement_map: dict) -> list[str | None]:
    """Each mention's substitute in ``replacement_map`` (``None`` when the map has none): the verifiers' one read of
    the map."""
    patches = {(r.original, r.label): r.synthetic for r in _parse_replacements(replacement_map)}
    return [patches.get((source[m.span.start : m.span.end], m.label)) for m in mentions]


def _leftovers(
    text: str, source: str, mentions: tuple[Mention, ...], replacement_map: dict, rule: LabelRule | None
) -> tuple[Leftover, ...]:
    """``count_values`` over the row, folded, less the output matches inside a label a patch spells (``label_spans``):
    a detected "Court" is not added by ``[REDACTED_COURT_NAME]``."""
    entities = [(m.span, m.label) for m in sorted(mentions, key=lambda m: m.span.start)]
    skip = label_spans(source, entities, replacement_map, text, rule)
    return count_values(source, entities, text, mode=MatchMode.FOLDED, skip_output=skip)


def _verify_no_original(
    text: str,
    source: str,
    mentions: tuple[Mention, ...],
    replacement_map: dict,
    assess: Assessor,
    *,
    rule: LabelRule | None = None,
) -> Assessment:
    """Whether the replaced text, substitutes included, holds no accepted mention's value more often than the source
    holds it outside every mention (``count_values``, the rule Rewrite's ``replacements_applied`` uses); the reason
    names each value over that bound. Never raises: an error could not be assessed."""
    try:
        leftovers = _leftovers(text, source, mentions, replacement_map, rule)
        over = [x for x in leftovers if x.over_bound]
        return assess(not over, format_cause(over))
    except Exception:
        return assess(None, "check_error")


def _verify_undetected_kept(
    text: str,
    source: str,
    mentions: tuple[Mention, ...],
    replacement_map: dict,
    assess: Assessor,
    *,
    rule: LabelRule | None = None,
) -> Assessment:
    """Whether the replaced text keeps no detected value that the source also holds outside every mention, counted
    folded (``count_values``, ``MatchMode.FOLDED``): a case or accent variant ("may" after a detected ``May``) that
    no span replaced fails this advisory, as Rewrite's ``undetected_value_kept`` flags it. Edits nothing. Never
    raises: an error could not be assessed."""
    try:
        leftovers = _leftovers(text, source, mentions, replacement_map, rule)
        kept = [x for x in leftovers if x.undetected_kept]
        return assess(not kept, format_cause(kept))
    except Exception:
        return assess(None, "check_error")


def _verify_placeholder_in_text(
    text: str,
    source: str,
    mentions: tuple[Mention, ...],
    replacement_map: dict,
    placeholders: object,
    assess: Assessor,
) -> Assessment:
    """Whether no accepted mention's substitute is a placeholder the map step placed in the row (``placeholders``, the
    fold's record). It reads that record and the patches, never ``text``, the rendered candidate, so a
    placeholder-shaped string the input already holds, or one the model proposed, does not fail it. Without that record it could not assess. Edits
    nothing; the cause counts the mentions. Never raises: an error could not be assessed."""
    if not isinstance(placeholders, tuple):
        return assess(None, "no_placeholder_record")
    try:
        placed = set(placeholders)
        count = sum(1 for patch in _patches(source, mentions, replacement_map) if patch in placed)
        return assess(not count, f"placeholders:{count}" if count else "")
    except Exception:
        return assess(None, "check_error")


def _log_stats(maps: pd.Series) -> None:
    if not logger.isEnabledFor(logging.DEBUG):
        return
    total = 0
    for rmap in maps:
        n = len(rmap.get("replacements", []))
        total += n
        logger.debug("  record replacement count: %d", n)
    logger.debug("replacement stats: %d unique entities replaced", total)


def declared_advisory_checks(workflow: Workflow) -> tuple[str, ...]:
    """The checks ``workflow``'s verifiers declare that it does not require, in operation order: what its advisories
    report whatever the data. Empty for Annotate, which declares only the required ``replacements_applied``."""
    required = set(workflow.requires)
    checks = (c for _, op in workflow.flatten() if op.is_verifier for c in op.checks if c not in required)
    return tuple(dict.fromkeys(checks))
