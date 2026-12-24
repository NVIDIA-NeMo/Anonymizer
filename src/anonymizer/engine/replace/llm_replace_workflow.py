# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from collections.abc import Callable, Container, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum, auto
from itertools import repeat
from math import inf
from typing import TYPE_CHECKING, Literal, assert_never

import pandas as pd
from data_designer.config.column_configs import LLMStructuredColumnConfig
from data_designer.config.models import ModelConfig
from data_designer.config.run_config import RunConfig
from pydantic import BaseModel

from anonymizer.config.models import ReplaceModelSelection
from anonymizer.engine.cells import normalize_payload, to_python
from anonymizer.engine.constants import (
    COL_DETECTED_CLAIMS,
    COL_ENTITIES_BY_VALUE,
    COL_ENTITIES_FOR_REPLACE,
    COL_ENTITIES_FOR_REPLACE_JSON,
    COL_ENTITY_EXAMPLES,
    COL_FINAL_ENTITIES,
    COL_REPLACEMENT_MAP,
    COL_REPLACEMENT_MAP_SOURCE,
    COL_REPLACEMENT_RETRY_CONTEXT,
    COL_SLOT_REDRAW_FORBIDDEN,
    COL_SLOT_REQUEST_ATTEMPT,
    COL_SLOT_REQUEST_ID,
    COL_SLOTS_FOR_REPLACE,
    COL_TEXT,
    DEFAULT_ENTITY_LABEL_CATEGORY,
    ENTITY_LABEL_EXAMPLES,
    RECORD_ID_COLUMN,
    _jinja,
)
from anonymizer.engine.detection.detect_step import DetectionClaims, ValuePairs, candidate_evidence
from anonymizer.engine.errors import AnonymizerWorkflowError
from anonymizer.engine.graph_core.session import BY_VALUE, FALLBACK, Decision, SessionView, Slot
from anonymizer.engine.graph_core.session import normalize as _fold
from anonymizer.engine.ndd.adapter import FailedRecord, NddAdapter
from anonymizer.engine.ndd.backend import BackendRun, DataDesignerBackend
from anonymizer.engine.ndd.context_budget import can_measure
from anonymizer.engine.ndd.model_loader import resolve_model_alias
from anonymizer.engine.ndd.prompt_size import PROMPT_CHAR_LIMIT, prompt_char_limit, rendered_prompt_chars
from anonymizer.engine.ndd.slot_column import SlotColumn, slot_column
from anonymizer.engine.prompt_utils import jinja_literal, substitute_placeholders
from anonymizer.engine.protection_policy import FailureStep
from anonymizer.engine.replace.occurrence_plan import (
    Binding,
    Key,
    ProposalRequest,
    TextRule,
    bind,
    build_request,
    render_copy,
)
from anonymizer.engine.replace.slot_batch import SlotBatch, SlotInput, prepare_batch
from anonymizer.engine.replace.substitute_text import _label_token, _recase
from anonymizer.engine.row_partitioning import ROW_ORDER_COL, cell_text, merge_and_reorder, split_rows
from anonymizer.engine.schemas import EntitiesByValueSchema, EntitiesSchema, EntityReplacementMapSchema, EntitySchema
from anonymizer.engine.schemas.replace import SlotReplacementMap
from anonymizer.engine.value_matching import FoldedValues, TextOccurrences, entity_spans, normalized, word_runs
from anonymizer.folds import label_key
from anonymizer.measurement import record_stage, stage_timer

if TYPE_CHECKING:
    from anonymizer.engine.graph_core.authoring import Datum, Mention

logger = logging.getLogger("anonymizer.replace.llm_workflow")
REPLACEMENT_MAP_SOURCE_LLM = "llm"
_NOT_A_MAP = object()  # a response cell that is not a mapping: ``match_answers`` reads it as an invalid answer

# Whether an alias the retry still answers more than once, with different substitutes, takes its first answer in
# response order (counted as ``duplicate_first_answer``) instead of failing its record. This constant is the rule's one
# place; ``generate_slot_assignments`` reads it.
SURVIVING_DUPLICATE_TAKES_FIRST_ANSWER = True

# Workflow-internal scratch columns used only to build the replacement-generator
# prompt. Created in `generate_map_only` and dropped before returning — nothing
# downstream consumes them, and they carry pyarrow-backed pandas extension
# dtypes that would break trace_dataframe.to_parquet round-trip.
_INTERNAL_COLUMNS = (COL_ENTITY_EXAMPLES, COL_ENTITIES_FOR_REPLACE, COL_ENTITIES_FOR_REPLACE_JSON)


@dataclass(frozen=True)
class LlmReplaceResult:
    dataframe: pd.DataFrame
    failed_records: list[FailedRecord]
    source_positions: tuple[int, ...] | None = None
    decisions: tuple[tuple[Decision, ...], ...] = ()  # per returned row, under a stable Session only
    placeholder_counts: dict[str, int] = field(default_factory=dict)  # minted this call, by cause
    # Per returned row: the placeholders the fold minted that the row's map holds, the row's one placeholder record;
    # None when the workflow keeps no such record, which the advisory reads as could not assess.
    placeholders: tuple[tuple[str, ...], ...] | None = None


@dataclass(frozen=True)
class SlotAssignmentResult:
    """``generate_slot_assignments``'s kept rows and the answers matched for each.

    ``dataframe`` holds the kept input rows in input order, without request columns; ``source_positions`` gives each
    one's input position and ``answered`` its ``(request, answers)``: the attempt-0 request, listing every alias of the
    record, and the substitute bound to each alias, which is the form ``occurrence_plan.plan_uses`` reads.
    ``due_positions`` are the rows the call answers: rows with no slot, and the rows it requests (a preview's first
    ones); a due row that is not kept has a failed record. ``problem_counts`` totals ``match_answers``'s problems over
    both attempts, by kind, plus ``duplicate_first_answer``: the aliases still duplicated after the retry that took
    their first answer. ``decisions`` and ``placeholder_counts`` keep ``LlmReplaceResult``'s fields: nothing is
    decided or minted here.
    """

    dataframe: pd.DataFrame
    failed_records: list[FailedRecord]
    source_positions: tuple[int, ...]
    answered: tuple[tuple[ProposalRequest, dict[str, str]], ...]
    due_positions: frozenset[int]
    problem_counts: dict[str, int] = field(default_factory=dict)
    decisions: tuple[tuple[Decision, ...], ...] = ()
    placeholder_counts: dict[str, int] = field(default_factory=dict)
    # Aliases supplied by the completeness retry, keyed by (request id, alias).
    retried: frozenset[tuple[str, str]] = frozenset()
    # A complete alias may serve another target even if its owner lacked a different answer.
    partial: tuple[tuple[ProposalRequest, dict[str, str]], ...] = ()


# The count-only fields the fold stage records (``LlmReplaceWorkflow.fold``), per call: refused slots by first cause
# (claims, own_text, missing_row, other) and the overlap of the first three; then the redraw (record mode only). Record
# mode counts per slot; the Session's pair fold counts per fold key (label, folded value) that took a placeholder, and
# leaves out the composed placeholders minted after the fold.
SUBSTITUTE_COUNT_FIELDS = (
    "substitute_refusals_claims",
    "substitute_refusals_own_text",
    "substitute_refusals_missing_row",
    "substitute_refusals_other",
    "substitute_refusals_overlap",
    "substitute_redraw_requests",
    "substitute_redraw_recovered",
    "substitute_placeholders_after_redraw",
    "substitute_redraw_skipped_over_limit",
    "substitute_redraw_failed",
)

# The attempt number of a redraw request (``LlmReplaceWorkflow.redraw_slots``): after the first request (0) and the
# retry of unanswered slots (1).
REDRAW_ATTEMPT = 2


@dataclass(frozen=True)
class RedrawResult:
    """``redraw_slots``' outcome per requested row: ``answers`` holds the substitute each alias was given (empty for a
    row that got none), and ``status`` is ``answered`` (the reply was read), ``over_limit`` (the size guard kept the
    request back) or ``failed`` (the request was sent and no reply could be read: dropped, refused for context width,
    or not a map)."""

    answers: tuple[dict[str, str], ...]
    status: tuple[Literal["answered", "over_limit", "failed"], ...]


def _pending(missing: Sequence[object], preview_num_records: int | None) -> list[int]:
    """The positions whose map is requested: every row with pairs to replace, or a preview's first such rows."""
    pending = [position for position, pairs in enumerate(missing) if pairs]
    return pending if preview_num_records is None else pending[:preview_num_records]


def answered_positions(dataframe: pd.DataFrame, preview_num_records: int | None) -> set[int]:
    """The ``dataframe`` positions ``generate_validated_maps`` answers: rows with nothing to replace, and the rows
    whose map it requests."""
    if COL_ENTITIES_BY_VALUE not in dataframe.columns:  # a caller's map workflow may take a frame without it
        return set(range(len(dataframe)))
    missing = [entity_pairs(EntitiesByValueSchema.from_raw(raw)) for raw in dataframe[COL_ENTITIES_BY_VALUE]]
    return {position for position, pairs in enumerate(missing) if not pairs} | set(
        _pending(missing, preview_num_records)
    )


class LlmReplaceWorkflow:
    """Generate replacement maps via LLM workflow."""

    def __init__(self, adapter: NddAdapter, *, max_prompt_chars: int = PROMPT_CHAR_LIMIT) -> None:
        """``max_prompt_chars`` is the longest map prompt sent, in characters, while the adapter's run renders with
        DataDesigner's secure engine; a record whose prompt renders longer is a failed record. Under the native engine,
        which has no length limit, nothing is measured. Engine-internal: the default is the longest prompt the secure
        engine renders."""
        self._adapter = adapter
        self._backend = DataDesignerBackend(adapter)
        self._max_prompt_chars = max_prompt_chars

    def generate_validated_maps(
        self,
        dataframe: pd.DataFrame,
        *,
        model_configs: list[ModelConfig],
        selected_models: ReplaceModelSelection,
        instructions: str | None = None,
        entities_column: str = COL_ENTITIES_BY_VALUE,
        preview_num_records: int | None = None,
        consistency: Literal["record", "run"] = "record",
        session: SessionView | None = None,
        identifiers: Sequence[str] | FoldedValues | None = None,
        absent: TextOccurrences | None = None,
    ) -> LlmReplaceResult:
        """Generate complete Substitute maps, retrying missing pairs once.

        Expected pairs are captured before generation. Schema-valid entries are
        filtered before checking coverage; accepted entries survive the retry.
        Rows still incomplete after that retry are reported as failed records.
        DataDesigner's schema-validation retries apply to each call. A failed
        completeness retry also fails only the affected records. The complete
        maps then go through ``_fold_replacement_maps`` under ``consistency``
        like any other proposal.

        Under a stable ``session``, that fold runs in ``"run"`` mode, starts
        from the Session's assignments and returns each kept row's decisions;
        any other ``session`` is ignored. A requested pair the Session already
        holds counts as covered when the model omits it: it takes the Session's
        substitute, is not retried and cannot fail its record.

        ``identifiers`` are the values no substitute of the call may hold, used as given: the replace route builds
        them with ``_identifier_values`` over every row detection returned, rows withheld before this step included.
        Without them the same builder runs over ``dataframe``. They reach the fold and its checks, never a request.

        The fold refuses a substitute that a row's own text holds outside its detected spans, or that ``absent`` (the
        texts of the call's Records missing from detector output, ``occurrence_plan.missing_texts``) holds.
        """
        view = session if session is not None and session.mode.stable_replacements else None
        if view is not None:
            consistency = "run"
        source = dataframe.copy()
        source[ROW_ORDER_COL] = range(len(source))
        if RECORD_ID_COLUMN not in source and not source.empty:
            raise AnonymizerWorkflowError(f"The Substitute map step's input has no {RECORD_ID_COLUMN} column")
        expected = [EntitiesByValueSchema.from_raw(raw) for raw in source[entities_column]]
        protected = (
            identifiers
            if isinstance(identifiers, FoldedValues)
            else FoldedValues(_call_identifiers(source, expected) if identifiers is None else identifiers)
        )
        finals = source[COL_FINAL_ENTITIES] if COL_FINAL_ENTITIES in source.columns else [None] * len(expected)
        copies = [_case_copies(entities, raw) for entities, raw in zip(expected, finals)]
        missing = [entity_pairs(entities) - set(copied) for entities, copied in zip(expected, copies)]
        accepted: list[dict[str, list[dict[str, str]]]] = [{"replacements": []} for _ in expected]
        pending = _pending(missing, preview_num_records)
        eligible = {position for position, pairs in enumerate(missing) if not pairs} | set(pending)
        failed: list[FailedRecord] = []
        dropped: set[int] = set()

        for attempt in range(2):
            if not pending:
                break
            batch = source.iloc[pending].drop(columns=[ROW_ORDER_COL])
            requested = [_entities_for_pairs(missing[position]) for position in pending]
            batch[COL_ENTITY_EXAMPLES] = [_create_entity_examples(entities) for entities in requested]
            batch[COL_ENTITIES_FOR_REPLACE] = [_enrich_entities_for_template(entities) for entities in requested]
            batch[COL_ENTITIES_FOR_REPLACE_JSON] = batch[COL_ENTITIES_FOR_REPLACE].apply(json.dumps)
            batch[ROW_ORDER_COL] = pending
            if attempt:
                # The retry sees the accepted entries as one record's fold would show them; the run's fold comes last.
                batch[COL_REPLACEMENT_RETRY_CONTEXT] = [
                    json.dumps(_fold_replacement_maps([accepted[p]], "record", [_requested_values(expected[p])])[0])
                    for p in pending
                ]
            try:
                result = self._run_generation(
                    batch,
                    model_configs=model_configs,
                    selected_models=selected_models,
                    instructions=instructions,
                    preview_num_records=preview_num_records,
                    retry=bool(attempt),
                )
            except AnonymizerWorkflowError:
                if not attempt:
                    raise
                # A wholly failed retry may raise instead of returning an empty
                # frame. Complete records from the first attempt still survive.
                for position in pending:
                    failed.append(
                        FailedRecord(
                            record_id=str(source[RECORD_ID_COLUMN].iloc[position]),
                            step=FailureStep.REPLACE_MAP_GENERATION,
                            reason="Replacement map retry failed before a complete map was returned",
                        )
                    )
                dropped.update(pending)
                pending = []
                break
            failed.extend(result.failed_records)
            returned: set[int] = set()
            for _, row in result.dataframe.iterrows():
                position = int(row[ROW_ORDER_COL])
                returned.add(position)
                filtered = _filter_replacement_map_to_input_entities(
                    raw_map=row.get(COL_REPLACEMENT_MAP),
                    parsed_entities=expected[position],
                    retry_unfilled=True,
                )
                additions = [
                    entry
                    for entry in filtered["replacements"]
                    if (entry["original"], entry["label"]) in missing[position]
                ]
                accepted[position]["replacements"].extend(additions)
                missing[position] -= {(entry["original"], entry["label"]) for entry in additions}
                if view is not None:
                    # A pair the Session holds is covered: the fold uses the Session's substitute for it anyway.
                    held = [
                        {"original": value, "label": label, "synthetic": synthetic}
                        for value, label in sorted(missing[position])
                        if (synthetic := view.lookup((BY_VALUE, label, _fold(value)))) is not None
                    ]
                    accepted[position]["replacements"].extend(held)
                    missing[position] -= {(entry["original"], entry["label"]) for entry in held}

            # Positional association survives duplicate record IDs and reordered
            # workflow output. Do not retry rows already dropped by DataDesigner.
            reported = Counter(failure.record_id for failure in result.failed_records)
            for position in sorted(set(pending) - returned):
                dropped.add(position)
                record_id = str(source[RECORD_ID_COLUMN].iloc[position])
                if reported[record_id]:
                    reported[record_id] -= 1
                else:
                    failed.append(
                        FailedRecord(
                            record_id, FailureStep.REPLACE_MAP_GENERATION, "Record missing from workflow output"
                        )
                    )
            pending = [position for position in pending if position in returned and missing[position]]
            if pending and attempt == 0:
                # Counts only: with entity_labels unset, a label may be model-written text.
                logger.warning(
                    "Substitution maps incomplete in %d record(s); retrying %d missing pair(s) once",
                    len(pending),
                    sum(len(missing[position]) for position in pending),
                )

        for position in pending:
            labels = dict(sorted(Counter(label for _, label in missing[position]).items()))
            failed.append(
                FailedRecord(
                    record_id=str(source[RECORD_ID_COLUMN].iloc[position]),
                    step=FailureStep.REPLACE_MAP_GENERATION,
                    reason=f"Replacement map incomplete after one retry: {len(missing[position])} requested pair(s) "
                    f"have no mapping (missing_by_label={labels})",
                )
            )
        kept = sorted(eligible - dropped - set(pending))
        output = source.iloc[kept].drop(columns=[ROW_ORDER_COL]).copy().reset_index(drop=True)
        output[COL_REPLACEMENT_MAP] = pd.Series([accepted[position] for position in kept], dtype=object)
        output[COL_REPLACEMENT_MAP_SOURCE] = REPLACEMENT_MAP_SOURCE_LLM
        texts = _own_texts(output)
        folded, decisions, placeholder_counts, placeholders = _fold_frame(
            output, entities_column, consistency, view, protected, texts=texts, absent=absent
        )
        output[COL_REPLACEMENT_MAP] = pd.Series(
            [
                _with_case_copies(m, copies[position], protected, TextRule(texts[i] if texts else None, absent))
                for i, (m, position) in enumerate(zip(folded, kept))
            ],
            dtype=object,
        )
        return LlmReplaceResult(
            dataframe=output,
            failed_records=failed,
            source_positions=tuple(kept),
            decisions=decisions,
            placeholder_counts=placeholder_counts,
            placeholders=placeholders,
        )

    def generate_slot_assignments(
        self,
        dataframe: pd.DataFrame,
        *,
        targets: Sequence[Datum],
        mentions: Iterable[Mention],
        model_configs: list[ModelConfig],
        selected_models: ReplaceModelSelection,
        instructions: str | None = None,
        preview_num_records: int | None = None,
        bindings: Mapping[Mention, Binding] | None = None,
        key: Key = "value",
        view: SessionView | None = None,
        requests: Sequence[ProposalRequest] | None = None,
    ) -> SlotAssignmentResult:
        """Ask for one substitute per slot of each row's mentions, by alias, retrying unanswered aliases once.

        Row ``i`` is ``targets[i]``. Each row's request is ``occurrence_plan.build_request`` over its mentions, under
        ``bindings`` (default: every mention unbound, record scope) and ``view``. A slot ``view`` holds keeps its line,
        marked held: its answer is optional, and it is never retried and never fails its record. The stock route
        supplies only unresolved owners. Each logical request can use several reads. Match each reply against the
        physical request id and attempt, which travel as row columns. An alias left without an answer (missing, a
        duplicate, or a row whose response is stale or malformed) is asked again once, with only answers from its
        own part shown by spelling. Accepted answers survive the retry. An alias the retry still answers more than once, differently,
        takes its first answer in response order while ``SURVIVING_DUPLICATE_TAKES_FIRST_ANSWER`` is on, and is
        counted as ``duplicate_first_answer``. A row still unanswered after the retry, or dropped by the workflow,
        is a failed record at ``REPLACE_MAP_GENERATION``; a failed first call raises, a failed retry fails only the
        retried rows. Substitute's record mode calls it from the route's map step.
        """
        if len(targets) != len(dataframe):
            raise ValueError(f"Expected one target per row: got {len(targets)} targets for {len(dataframe)} rows")
        source = dataframe.copy()
        if RECORD_ID_COLUMN not in source and not source.empty:
            raise AnonymizerWorkflowError(f"The Substitute map step's input has no {RECORD_ID_COLUMN} column")
        if requests is None:
            by_target: dict[Datum, list[Mention]] = {}
            for mention in mentions:
                by_target.setdefault(mention.datum, []).append(mention)
            if bindings is None:
                bindings = bind((m for ms in by_target.values() for m in ms), (), "record")
            requests = [
                build_request(str(position), 0, target, by_target.get(target, ()), bindings, key=key, view=view)
                for position, target in enumerate(targets)
            ]
        elif len(requests) != len(targets) or any(r.target != t for r, t in zip(requests, targets)):
            raise ValueError("Expected one request for each supplied target in order")
        requests = list(requests)  # Keep physical read choices for redraw without mutating caller requests.
        answers: list[dict[str, str]] = [{} for _ in requests]
        retried: set[tuple[str, str]] = set()
        missing = [list(request.entries) for request in requests]
        pending = _pending(missing, preview_num_records)
        due = {position for position, aliases in enumerate(missing) if not aliases} | set(pending)
        failed: list[FailedRecord] = []
        dropped: set[int] = set()
        problems: Counter[str] = Counter()
        duplicates: dict[int, int] = {}
        first_answered: dict[int, int] = {}  # per retried row, the duplicated aliases that took their first answer

        # Only the aliases answered in a slice remain restricted on redraw. A sparse retry
        # must not narrow unrelated aliases that were answered in the complete request.
        windowed: dict[int, set[str]] = {}
        attempts = [SlotInput(i, requests[i]) for i in pending]
        for attempt in range(2):
            if not pending:
                break
            batch = self._slot_batch(source, attempts, model_configs, selected_models, instructions, attempt)
            for part in batch.packed.parts:
                position = attempts[part.parent].position
                if part.shared_view is not None and not attempt:
                    requests[position] = replace(requests[position], shared_view=part.shared_view)
                if part.view.read_start or part.view.read_end < len(requests[position].target.text):
                    windowed.setdefault(position, set()).update(part.aliases)
            try:
                result = self._send_slots(
                    batch, model_configs, selected_models, instructions, preview_num_records, attempt
                )
            except AnonymizerWorkflowError:
                if not attempt:
                    raise
                # A wholly failed retry may raise instead of returning an empty frame; first-attempt rows survive.
                for position in pending:
                    failed.append(
                        FailedRecord(
                            record_id=str(source[RECORD_ID_COLUMN].iloc[position]),
                            step=FailureStep.REPLACE_MAP_GENERATION,
                            reason="Replacement map retry failed before a complete map was returned",
                        )
                    )
                dropped.update(pending)
                pending = []
                break

            # A physical omission cannot authorize a retry, but other complete aliases may serve independent targets.
            gathered = batch.packed.gather(
                _responses(result),
                on_duplicate=_first_answers if attempt and SURVIVING_DUPLICATE_TAKES_FIRST_ANSWER else None,
            )
            absent = set(batch.refusals)
            for item, reply in zip(attempts, gathered, strict=True):
                position = item.position
                if reply.missing_parts:
                    absent.add(position)
                found = [(kind, a) for kind, a in reply.problems if kind != "missing" or a not in item.request.held]
                problems.update(kind for kind, _ in found)
                answers[position].update(reply.answers)
                if attempt:
                    retried.update((requests[position].request_id, alias) for alias in reply.answers)
                    firsts = sum(kind == "duplicate_first_answer" for kind, _ in found)
                    if firsts:
                        first_answered[position] = first_answered.get(position, 0) + firsts
                    duplicates[position] = (
                        duplicates.get(position, 0) + sum(kind == "duplicate" for kind, _ in found) - firsts
                    )

            reported: Counter[str] = Counter()
            for failure in result.failed_records:
                if failure.record_id in batch.split_ids:
                    position = batch.split_ids[failure.record_id]
                    if position in dropped:
                        continue
                    dropped.add(position)
                    failure = replace(failure, record_id=str(source[RECORD_ID_COLUMN].iloc[position]))
                else:
                    reported[failure.record_id] += 1
                failed.append(failure)
            for position in sorted(absent - dropped):
                record_id = str(source[RECORD_ID_COLUMN].iloc[position])
                if reported[record_id]:
                    reported[record_id] -= 1
                else:
                    reason = batch.refusals.get(position, "Record missing from workflow output")
                    failed.append(FailedRecord(record_id, FailureStep.REPLACE_MAP_GENERATION, reason))
            dropped.update(absent)
            for position in pending:
                missing[position] = [
                    a for a in missing[position] if a not in answers[position] and a not in requests[position].held
                ]
            pending = [p for p in pending if p not in dropped and missing[p]]
            if pending and attempt == 0:
                # Retain only accepted context from the same physical prompt. Never combine separate parts on retry.
                retries = []
                for part in batch.packed.parts:
                    position = attempts[part.parent].position
                    if position not in pending:
                        continue
                    unanswered = [a for a in part.aliases if a in missing[position]]
                    if unanswered:
                        original = part.request
                        retries.append(
                            SlotInput(
                                position,
                                original.subset(unanswered, 1),
                                windowed=position in windowed,
                                accepted=json.dumps(_accepted_by_spelling(original, answers[position])),
                            )
                        )
                attempts = retries
                logger.warning(
                    "Slot answers incomplete in %d record(s); retrying %d unanswered slot(s) once",
                    len(pending),
                    sum(len(missing[position]) for position in pending),
                )

        if first_answered:
            # Counts only: the answers are model-written text.
            logger.warning(
                "Slot answers still duplicated after the retry; took the first answer for %d slot(s) in %d record(s)",
                sum(first_answered.values()),
                len(first_answered),
            )
        for position in pending:
            duplicate = duplicates.get(position, 0)
            failed.append(
                FailedRecord(
                    record_id=str(source[RECORD_ID_COLUMN].iloc[position]),
                    step=FailureStep.REPLACE_MAP_GENERATION,
                    reason=f"Replacement map incomplete after one retry: {len(missing[position])} requested slot(s) "
                    f"have no answer (missing={len(missing[position]) - duplicate}, duplicate={duplicate})",
                )
            )
        kept = sorted(due - dropped - set(pending))

        def answered(i: int) -> tuple[ProposalRequest, dict[str, str]]:
            # Redraw uses this same request's subset, including for a partially failed owner.
            request = requests[i]
            if i in windowed:
                request = replace(request, windowed=frozenset(windowed[i]))
            return request, answers[i]

        return SlotAssignmentResult(
            dataframe=source.iloc[kept].copy().reset_index(drop=True),
            failed_records=failed,
            source_positions=tuple(kept),
            answered=tuple(answered(i) for i in kept),
            due_positions=frozenset(due),
            problem_counts=dict(problems),
            retried=frozenset(retried),
            partial=tuple(answered(i) for i in sorted(due - set(kept)) if answers[i]),
        )

    def redraw_slots(
        self,
        dataframe: pd.DataFrame,
        *,
        requests: Sequence[ProposalRequest],
        forbidden: Sequence[Sequence[str]],
        model_configs: list[ModelConfig],
        selected_models: ReplaceModelSelection,
        instructions: str | None = None,
        preview_num_records: int | None = None,
    ) -> RedrawResult:
        """Ask once more for the slots of each row's ``requests[i]`` (the slots refused in that row's Record), naming
        ``forbidden[i]`` (only that Record's refused candidates) as values not to use. Each part is read by
        ``match_answers`` at ``REDRAW_ATTEMPT``; no retry follows. The request passes the size guard: a row over the
        limit is not sent (``over_limit``). A row whose reply is dropped, refused or unreadable is ``failed``, and so is
        every row of a request that raises a workflow error. A redraw never fails a Record: the caller places what
        stays refused or unanswered. In a preview (``preview_num_records``), the redraw is a preview request, as the
        first request and the retry are; its rows are all among the Records the preview reached."""
        if len(requests) != len(dataframe) or len(forbidden) != len(dataframe):
            raise ValueError("Expected one redraw request and one forbidden list per row")
        answers: list[dict[str, str]] = [{} for _ in requests]
        status: list[Literal["answered", "over_limit", "failed"]] = ["failed"] * len(requests)
        if not requests:
            return RedrawResult((), ())
        inputs = [SlotInput(i, request, forbidden=tuple(forbidden[i])) for i, request in enumerate(requests)]
        batch = self._slot_batch(dataframe, inputs, model_configs, selected_models, instructions, REDRAW_ATTEMPT)
        sent = {part.parent for part in batch.packed.parts}
        for i in set(batch.refusals) - sent:
            status[i] = "over_limit"
        try:
            result = self._send_slots(
                batch, model_configs, selected_models, instructions, preview_num_records, REDRAW_ATTEMPT
            )
        except AnonymizerWorkflowError:
            logger.warning(
                "A replacement redraw request failed for %d record(s); their slots take placeholders", len(sent)
            )
            return RedrawResult(tuple(answers), tuple(status))
        # Keep every envelope until duplicate detection, including malformed cells at the same position.
        replies = (
            (
                index,
                response if response["replacements"] is not _NOT_A_MAP and response["replacements"] is not None else {},
            )
            for index, response in _responses(result)
        )
        for i, reply in enumerate(batch.packed.gather(replies)):
            answers[i] = reply.answers
            if i in sent and not reply.missing_parts and not any(kind == "stale" for kind, _ in reply.problems):
                status[i] = "answered"
        return RedrawResult(tuple(answers), tuple(status))

    def generate_map_only(
        self,
        dataframe: pd.DataFrame,
        *,
        model_configs: list[ModelConfig],
        selected_models: ReplaceModelSelection,
        instructions: str | None = None,
        entities_column: str = COL_ENTITIES_BY_VALUE,
        preview_num_records: int | None = None,
        consistency: Literal["record", "run"] = "record",
    ) -> LlmReplaceResult:
        working_df = dataframe.copy()

        # Parse the per-row entity payload once, then reuse it for prompt inputs.
        parsed_entities = working_df[entities_column].apply(EntitiesByValueSchema.from_raw)
        working_df[COL_ENTITY_EXAMPLES] = parsed_entities.apply(_create_entity_examples)
        working_df[COL_ENTITIES_FOR_REPLACE] = parsed_entities.apply(_enrich_entities_for_template)
        working_df[COL_ENTITIES_FOR_REPLACE_JSON] = working_df[COL_ENTITIES_FOR_REPLACE].apply(json.dumps)

        # Partition: rows with an empty entity list bypass replacement-map generation.
        entity_rows, passthrough_rows = split_rows(working_df, column=COL_ENTITIES_FOR_REPLACE, predicate=bool)
        passthrough_rows[COL_REPLACEMENT_MAP] = [{"replacements": []} for _ in range(len(passthrough_rows))]
        passthrough_rows[COL_REPLACEMENT_MAP_SOURCE] = REPLACEMENT_MAP_SOURCE_LLM

        if entity_rows.empty:
            record_stage(
                "LlmReplaceWorkflow.fold",
                elapsed_sec=0.0,
                consistency=consistency,
                input_row_count=len(dataframe),
                entry_count=0,
                records_with_placeholder=0,
                fallback_counts={},
            )
            return LlmReplaceResult(
                dataframe=merge_and_reorder(passthrough_rows).drop(columns=list(_INTERNAL_COLUMNS), errors="ignore"),
                failed_records=[],
                source_positions=tuple(range(len(dataframe))),
            )

        # Only rows with actual entities are sent to the LLM.
        run_result = self._run_generation(
            entity_rows,
            model_configs=model_configs,
            selected_models=selected_models,
            instructions=instructions,
            preview_num_records=preview_num_records,
        )
        output_df = run_result.dataframe.copy()
        # Drop any LLM-returned replacements that were not requested for this row. With no row (every entity row
        # failed) there is nothing to filter, and ``apply`` would call the filter once on an empty row.
        output_df[COL_REPLACEMENT_MAP] = (
            pd.Series(dtype=object)
            if output_df.empty
            else output_df.apply(
                lambda row: _filter_replacement_map_to_input_entities(
                    raw_map=row.get(COL_REPLACEMENT_MAP, {"replacements": []}),
                    parsed_entities=EntitiesByValueSchema.from_raw(row.get(entities_column, {})),
                ),
                axis=1,
            )
        )
        output_df[COL_REPLACEMENT_MAP_SOURCE] = REPLACEMENT_MAP_SOURCE_LLM

        # Input positions of the rows that came back, in output order: the rows the LLM dropped are absent.
        positions = tuple(sorted((*passthrough_rows[ROW_ORDER_COL], *output_df[ROW_ORDER_COL])))
        # A part with no rows is left out: every entity row may have failed (a record too long for one map request).
        combined = merge_and_reorder(*([part for part in (output_df, passthrough_rows) if len(part)] or [output_df]))
        # Rewrite's map: no call-wide identifier set (the fold refuses only the record's own values here).
        combined[COL_REPLACEMENT_MAP], _, _, _ = _fold_frame(combined, entities_column, consistency)
        if combined.empty:  # an empty fold result would make the column float64
            combined[COL_REPLACEMENT_MAP] = combined[COL_REPLACEMENT_MAP].astype(object)
        return LlmReplaceResult(
            dataframe=combined.drop(columns=list(_INTERNAL_COLUMNS), errors="ignore"),
            failed_records=run_result.failed_records,
            source_positions=positions,
        )

    def _run_generation(
        self,
        dataframe: pd.DataFrame,
        *,
        model_configs: list[ModelConfig],
        selected_models: ReplaceModelSelection,
        instructions: str | None,
        preview_num_records: int | None,
        retry: bool = False,
    ) -> BackendRun:
        column = LLMStructuredColumnConfig(
            name=COL_REPLACEMENT_MAP,
            prompt=_get_replacement_mapping_prompt(
                entities_column=COL_ENTITIES_FOR_REPLACE,
                instructions=instructions,
                retry=retry,
            ),
            model_alias=resolve_model_alias("replacement_generator", selected_models),
            output_format=EntityReplacementMapSchema,
        )
        return self._run_request(
            dataframe, column, model_configs=model_configs, preview_num_records=preview_num_records, retry=retry
        )

    def _slot_batch(
        self,
        source: pd.DataFrame,
        inputs: list[SlotInput],
        model_configs: list[ModelConfig],
        selected_models: ReplaceModelSelection,
        instructions: str | None,
        attempt: int,
    ) -> SlotBatch:
        adapter = getattr(self, "_adapter", None)
        if adapter is None:
            # A custom workflow can supply its own generation method without a DataDesigner adapter.
            return prepare_batch(source, inputs, _slot_fields, lambda _: None)
        column = _slot_column(selected_models, instructions, retry=attempt == 1, redraw=attempt == REDRAW_ATTEMPT)
        config = getattr(adapter, "run_config", None)
        config = config if isinstance(config, RunConfig) else None

        limit = prompt_char_limit(config)
        if limit is not None:
            limit = min(limit, self._max_prompt_chars)

        def too_long(record: dict[str, object]) -> str | None:
            if limit is not None:
                chars = rendered_prompt_chars(
                    column.prompt, record, keep_scalar_strings=bool(config and config.keep_template_scalar_strings)
                )
                if chars is not None and chars > limit:
                    return _too_long_reason(record.get(COL_TEXT), chars, limit, retry=attempt == 1)
            return None

        budget = getattr(type(adapter), "slot_budget", None)
        if budget is not None:
            with adapter.slot_budget(column, model_configs, self._max_prompt_chars) as fits:
                # Stock sizing includes the renderer. A custom budget only decides deployment fit.
                stock = budget is NddAdapter.slot_budget
                batch = prepare_batch(
                    source,
                    inputs,
                    _slot_fields,
                    fits if stock else lambda r: False if too_long(r) else fits(r),
                    too_long,
                    probe_long=not stock or can_measure(column.model_alias),
                    read_limit=limit,
                )
        else:
            # An adapter without deployment information still observes the secure template limit.
            batch = prepare_batch(
                source, inputs, _slot_fields, lambda r: False if too_long(r) else None, too_long, read_limit=limit
            )
        column.retain(zip(batch.frame.get(COL_SLOT_REQUEST_ID, ()), batch.frame.get(COL_SLOT_REQUEST_ATTEMPT, ())))
        return replace(batch, column=column)

    def _send_slots(
        self,
        batch: SlotBatch,
        model_configs: list[ModelConfig],
        selected_models: ReplaceModelSelection,
        instructions: str | None,
        preview_num_records: int | None,
        attempt: int,
    ) -> BackendRun:
        if not batch.packed.parts:
            return BackendRun(batch.frame, [], (), 0)
        return self._run_slot_generation(
            batch.frame,
            column=batch.column,
            model_configs=model_configs,
            selected_models=selected_models,
            instructions=instructions,
            preview_num_records=None if preview_num_records is None else len(batch.frame),
            retry=attempt == 1,
            redraw=attempt == REDRAW_ATTEMPT,
        )

    def _run_slot_generation(
        self,
        dataframe: pd.DataFrame,
        *,
        model_configs: list[ModelConfig],
        selected_models: ReplaceModelSelection,
        instructions: str | None,
        preview_num_records: int | None,
        retry: bool,
        redraw: bool = False,
        skipped: list[int] | None = None,
        column: LLMStructuredColumnConfig | None = None,
    ) -> BackendRun:
        if column is None:
            column = _slot_column(selected_models, instructions, retry=retry, redraw=redraw)
        return self._run_request(
            dataframe,
            column,
            model_configs=model_configs,
            preview_num_records=preview_num_records,
            retry=retry,
            skipped=skipped,
        )

    def _run_request(
        self,
        dataframe: pd.DataFrame,
        column: LLMStructuredColumnConfig,
        *,
        model_configs: list[ModelConfig],
        preview_num_records: int | None,
        retry: bool,
        skipped: list[int] | None = None,
    ) -> BackendRun:
        """Send one map request over ``dataframe``'s rows, less each row whose prompt renders longer than
        ``self._max_prompt_chars``: that row is a failed record at ``REPLACE_MAP_GENERATION`` and is not sent, or, with
        ``skipped``, its position goes there instead and it fails nothing (the redraw). With no row left, nothing is
        sent. A preview measures only the rows it runs, its first ``preview_num_records``. A run
        under DataDesigner's native engine, which renders any length, is not measured; the adapter's run config also
        says how the row's columns are prepared (``keep_template_scalar_strings``)."""
        if preview_num_records is not None:
            dataframe = dataframe.iloc[:preview_num_records]
        run_config = getattr(self._adapter, "run_config", None)
        run_config = run_config if isinstance(run_config, RunConfig) else None
        measured = prompt_char_limit(run_config) is not None
        keep_scalar_strings = run_config is not None and run_config.keep_template_scalar_strings
        failed: list[FailedRecord] = []
        sent: list[int] = []
        for position, record in enumerate(dataframe.to_dict("records")):
            prompt_chars = (
                rendered_prompt_chars(column.prompt, record, keep_scalar_strings=keep_scalar_strings)
                if measured
                else None
            )
            if prompt_chars is None or prompt_chars <= self._max_prompt_chars:
                sent.append(position)
                continue
            if skipped is not None:
                skipped.append(position)
                continue
            failed.append(
                FailedRecord(
                    record_id=str(record.get(RECORD_ID_COLUMN, "")),
                    step=FailureStep.REPLACE_MAP_GENERATION,
                    reason=_too_long_reason(record.get(COL_TEXT), prompt_chars, self._max_prompt_chars, retry=retry),
                )
            )
        if failed:
            # Counts only: the rows hold record text.
            logger.warning(
                "%d record(s) too long for one replacement map request; each is listed as a failed record", len(failed)
            )
        if not sent:
            empty = dataframe.iloc[0:0].copy()
            empty[COL_REPLACEMENT_MAP] = pd.Series(dtype=object)
            return BackendRun(empty, failed, (), 0)
        batch = dataframe if len(sent) == len(dataframe) else dataframe.iloc[sent]
        run = self._backend.run(
            batch,
            model_configs=model_configs,
            columns=[column],
            workflow_name="replace-map-generation",
            preview_num_records=len(batch) if preview_num_records is not None else None,
        )
        return BackendRun(
            run.dataframe,
            [*failed, *run.failed_records],
            tuple(sent[position] for position in run.source_positions),
            run.observed_requests,
        )


def _too_long_reason(text: object, prompt_chars: int, limit: int, *, retry: bool) -> str:
    """The failure reason of a record whose map request renders longer than ``limit``: counts only."""
    request = "retry request" if retry else "request"
    record = f"the record has {len(text):,} characters and " if isinstance(text, str) else ""
    return (
        f"Replacement map {request} too long: {record}its prompt renders to {prompt_chars:,} characters, over the "
        f"{limit:,}-character prompt limit; the record is too long for one map request"
    )


def entity_pairs(entities: EntitiesByValueSchema) -> set[tuple[str, str]]:
    """The ``(value, label)`` pairs of a by-value entity list, skipping an empty value or label."""
    return {
        (entity.value, label)
        for entity in entities.entities_by_value
        for label in entity.labels
        if entity.value and label
    }


def _responses(result: BackendRun) -> Iterable[tuple[int, dict[str, object]]]:
    """Require agreement between transport position and the physical row's placement envelope."""
    for index, (_, row) in zip(result.source_positions, result.dataframe.iterrows(), strict=True):
        position = to_python(row.get(ROW_ORDER_COL))
        if type(position) is int and position == index:
            yield index, _slot_response(row)
        else:
            yield index, {"replacements": None}


def _slot_fields(item: SlotInput, request: ProposalRequest) -> dict[str, object]:
    row: dict[str, object] = {
        COL_SLOTS_FOR_REPLACE: _slot_lines(request),
        COL_ENTITY_EXAMPLES: _create_entity_examples(_slot_entities(request)),
    }
    if item.accepted is not None:
        row[COL_REPLACEMENT_RETRY_CONTEXT] = item.accepted
    if request.attempt == REDRAW_ATTEMPT:
        values = item.forbidden
        if len(values) == len(item.request.entries):
            values = tuple(v for a, v in zip(item.request.entries, values) if a in request.entries)
        row[COL_SLOT_REDRAW_FORBIDDEN] = list(dict.fromkeys(values))
    return row


def _slot_column(
    selected_models: ReplaceModelSelection, instructions: str | None, *, retry: bool, redraw: bool
) -> SlotColumn:
    return slot_column(
        name=COL_REPLACEMENT_MAP,
        prompt=_get_replacement_mapping_prompt(
            entities_column=COL_SLOTS_FOR_REPLACE,
            instructions=instructions,
            retry=retry,
            entity_heading=_SLOT_HEADING,
            entity_line=_SLOT_LINE,
            redraw=redraw,
        ),
        model_alias=resolve_model_alias("replacement_generator", selected_models),
        output_format=SlotReplacementMap,
    )


def _line_labels(line: Mapping[str, object]) -> list[str]:
    """A request line's labels, as strings."""
    labels = line.get("labels")
    return [str(label) for label in labels] if isinstance(labels, list) else []


def _slot_lines(request: ProposalRequest) -> list[dict[str, str]]:
    """The request's alias lines as the prompt lists them."""
    return [
        {"id": str(line["id"]), "value": str(line["value"]), "labels_str": ", ".join(_line_labels(line))}
        for line in request.lines()
    ]


def _slot_entities(request: ProposalRequest) -> EntitiesByValueSchema:
    """The request's shown spellings and labels, for the pair request's label examples."""
    return EntitiesByValueSchema.model_validate(
        {"entities_by_value": [{"value": line["value"], "labels": _line_labels(line)} for line in request.lines()]}
    )


def _accepted_by_spelling(request: ProposalRequest, answers: Mapping[str, str]) -> dict[str, list[dict[str, object]]]:
    """The retry's context: each answered alias as its shown spelling, labels and substitute, with no alias."""
    return {
        "replacements": [
            {"original": line["value"], "labels": _line_labels(line), "synthetic": answers[str(line["id"])]}
            for line in request.lines()
            if line["id"] in answers
        ]
    }


def _slot_response(row: pd.Series) -> dict[str, object]:
    """A returned row as ``match_answers`` reads it: the row's own request id and attempt, and its answers. A cell
    that is not a mapping is an invalid answer, never an exception."""
    cell = normalize_payload(row.get(COL_REPLACEMENT_MAP))
    if isinstance(cell, Mapping):
        replacements = cell.get("replacements")
    else:
        replacements = None if cell is None else _NOT_A_MAP
    return {
        "request_id": to_python(row.get(COL_SLOT_REQUEST_ID)),
        "attempt": to_python(row.get(COL_SLOT_REQUEST_ATTEMPT)),
        "replacements": replacements,
    }


def _first_answers(response: Mapping[str, object], aliases: set[str]) -> dict[str, str]:
    """Each of ``aliases``' first answer in ``response``, in response order, among the answers ``match_answers``
    accepts as answers: a mapping with that id and a ``synthetic`` holding a non-space character."""
    firsts: dict[str, str] = {}
    items = response.get("replacements")
    for item in items if isinstance(items, list) else ():
        if (
            not isinstance(item, Mapping)
            or not isinstance(alias := item.get("id"), str)
            or alias not in aliases
            or alias in firsts
        ):
            continue
        if isinstance(synthetic := item.get("synthetic"), str) and synthetic.strip():
            firsts[alias] = synthetic
    return firsts


def _case_copies(entities: EntitiesByValueSchema, final_entities: object) -> dict[tuple[str, str], str]:
    """Each ``(value, label)`` pair of ``entities`` that is an upper-case copy the repeat step spanned, to the value it
    copies: a value in upper case whose every span in ``final_entities`` is a repeat (``source="repeat"``), with a
    title-case value under the same label whose ``str.upper`` it is. The copied value's own spans may all be repeats
    too (a longer span can cover the one the detector kept); it is still requested. The map step does not request a
    copy; it takes the copied value's substitute (``_with_case_copies``)."""
    spans = EntitiesSchema.from_raw(final_entities).entities
    repeated = {e.value for e in spans if e.source == "repeat"} - {e.value for e in spans if e.source != "repeat"}
    if not repeated:
        return {}
    pairs = entity_pairs(entities)
    titled = {
        (value.upper(), label): value for value, label in sorted(pairs) if value.istitle() and not value.isupper()
    }
    return {
        (value, label): titled[(value, label)]
        for value, label in pairs
        if value in repeated and value.isupper() and (value, label) in titled
    }


def _with_case_copies(
    replacement_map: dict, copies: dict[tuple[str, str], str], identifiers: FoldedValues, texts: TextRule
) -> dict:
    """``replacement_map`` with an entry for each copy in ``copies`` (``_case_copies``): the copied value's
    substitute under the same label, re-cased to the copy (``_recase``; a placeholder is kept as minted). The fold
    checked the substitute. The copy uses the re-cased form when it has the same value key and passes the same
    call-wide identifier and text checks. Otherwise it keeps the substitute the fold accepted."""
    if not copies:
        return replacement_map
    entries = replacement_map.get("replacements", [])
    by_pair = {(e["original"], e["label"]): e["synthetic"] for e in entries}
    added = []
    for (copy, label), value in sorted(copies.items()):
        if (synthetic := by_pair.get((value, label))) is None:
            continue
        synthetic = render_copy(synthetic, copy, value, identifiers, texts)
        added.append({"original": copy, "label": label, "synthetic": synthetic})
    return {**replacement_map, "replacements": [*entries, *added]} if added else replacement_map


def _entities_for_pairs(pairs: set[tuple[str, str]]) -> EntitiesByValueSchema:
    grouped: dict[str, list[str]] = {}
    for value, label in sorted(pairs):
        grouped.setdefault(value, []).append(label)
    return EntitiesByValueSchema.model_validate(
        {
            "entities_by_value": [{"value": value, "labels": labels} for value, labels in grouped.items()],
        }
    )


def _fold_frame(
    frame: pd.DataFrame,
    entities_column: str,
    consistency: Literal["record", "run"],
    view: SessionView | None = None,
    identifiers: FoldedValues | None = None,
    *,
    texts: list[TextOccurrences] | None = None,
    absent: TextOccurrences | None = None,
) -> tuple[list[dict], tuple[tuple[Decision, ...], ...], dict[str, int], tuple[tuple[str, ...], ...]]:
    """``_fold_replacement_maps`` over ``frame``'s maps, recorded as the ``LlmReplaceWorkflow.fold`` stage: the maps,
    each row's decisions under ``view``, the placeholders minted, by cause, and each row's placed placeholders (its
    ``placed``). ``identifiers`` is the call's ``_call_identifiers``. With ``texts`` (Substitute's pair path), each
    row's text outside its detected spans (``COL_TEXT``, ``COL_FINAL_ENTITIES``) refuses the substitutes it holds;
    ``absent`` (texts of the call's Records missing from detector output) refuses the substitutes it holds in every
    row."""
    requested = [_requested_values(EntitiesByValueSchema.from_raw(v)) for v in frame[entities_column]]
    spans = None
    if view is not None and COL_FINAL_ENTITIES in frame.columns:
        spans = [_first_offsets(raw) for raw in frame[COL_FINAL_ENTITIES]]
    tally: Counter[tuple[str, ...]] = Counter()
    decisions: list[tuple[Decision, ...]] = []
    placed: list[tuple[str, ...]] = []
    placeholder_counts: Counter[str] = Counter()
    with stage_timer("LlmReplaceWorkflow.fold", consistency=consistency, input_row_count=len(frame)) as fields:
        maps = _fold_replacement_maps(
            frame[COL_REPLACEMENT_MAP].tolist(),
            consistency,
            requested,
            tally,
            view,
            decisions,
            spans,
            identifiers,
            placed,
            texts,
            absent,
        )
        fields["entry_count"] = sum(len(m.get("replacements", [])) for m in maps)
        fields["records_with_placeholder"] = tally.pop(("records_with_placeholder",), 0)
        # The count-only refusal fields: placeholders by first cause; the pair path sends no redraw.
        refusals = {f: 0 for f in SUBSTITUTE_COUNT_FIELDS}
        for key in [k for k in tally if len(k) == len(_REFUSAL_KEY) + 1 and k[:-1] == _REFUSAL_KEY]:
            refusals[key[-1]] += tally.pop(key)
        fields.update(refusals)
        fallbacks: dict[str, dict[str, int]] = {}
        for (label, step), n in sorted(tally.items()):
            fallbacks.setdefault(label, {})[step] = n
            if step.startswith("placeholder_"):
                placeholder_counts[step.removeprefix("placeholder_")] += n
        fields["fallback_counts"] = fallbacks
    return maps, tuple(decisions), dict(placeholder_counts), tuple(placed)


# Labels that follow the name rule in ``_identifying``: a single word under them is often a common word or another
# person's first name, so only a multi-word value or one with an ID token (``_has_id_token``) is in the call-wide set.
_NAME_LABELS = frozenset({"first_name", "last_name", "user_name"})

# The shortest identifier, in folded characters, that the call-wide set refuses.
_MIN_REFUSED_IDENTIFIER_LENGTH = 4


class _LabelKind(StrEnum):
    ATTRIBUTE = auto()  # a quasi-identifier of ``DEFAULT_ENTITY_LABEL_CATEGORY``
    IDENTIFIER = auto()  # a direct identifier of the table other than a name label
    NAME = auto()  # ``_NAME_LABELS``
    UNKNOWN = auto()  # a label outside the table


def _label_kind(label: str) -> _LabelKind:
    key = label_key(label)
    if key in _NAME_LABELS:
        return _LabelKind.NAME
    match DEFAULT_ENTITY_LABEL_CATEGORY.get(key):
        case "quasi_identifier":
            return _LabelKind.ATTRIBUTE
        case "direct_identifier":
            return _LabelKind.IDENTIFIER
        case _:
            return _LabelKind.UNKNOWN


def _long_enough_to_refuse(value: str) -> bool:
    """An identifier too short to refuse would block every substitute holding it as a word: a CVV "123" is not."""
    return len(normalized(value).strip()) >= _MIN_REFUSED_IDENTIFIER_LENGTH


def _has_id_token(value: str) -> bool:
    """Whether some whitespace-separated token of ``value``'s ``normalized`` form has a digit and at least
    ``_MIN_REFUSED_IDENTIFIER_LENGTH`` characters: "W3916020", "jdoe_42" and "555 0199" do; "Room 12" and
    "type 2 diabetes" do not."""
    return any(
        len(token) >= _MIN_REFUSED_IDENTIFIER_LENGTH and any(c.isdecimal() for c in token)
        for token in normalized(value).split()
    )


def _name_like(label: str) -> bool:
    """Whether a label outside the table names a name: its ``label_key`` ends in "name" (``pet_name``, ``full_name``).

    It also matches labels such as ``filename`` or ``hostname``; a two-word value under those is refused too.
    """
    return label_key(label).endswith("name")


def _identifying(value: str, label: str) -> bool:
    """Whether ``value`` detected under ``label`` in one record is refused as a substitute in every record of the
    call (``_call_identifiers``)."""
    match _label_kind(label):
        case _LabelKind.ATTRIBUTE:
            return False
        case _LabelKind.IDENTIFIER:
            return _long_enough_to_refuse(value)
        case _LabelKind.NAME:
            return word_runs(value) >= 2 or _has_id_token(value)
        case _LabelKind.UNKNOWN:
            return _has_id_token(value) or (_name_like(label) and word_runs(value) >= 2)
        case kind:
            assert_never(kind)


@dataclass(frozen=True)
class _IdentifierRow:
    """A returned row's independent claim sets. Kept spans can compose a name after collapse."""

    text: str
    claims: tuple[DetectionClaims, ...]
    effective: ValuePairs = ()
    kept: tuple[EntitySchema, ...] = ()


def _frame_claims(frame: pd.DataFrame, views: Iterable[object]) -> Iterable[_IdentifierRow]:
    """Read pre-detected evidence before collapse. A partial view cannot erase a supplied span.
    Keep a separate claims cell independent so its spans cannot join the final spans into a new name.
    """
    n = len(frame)
    cells = zip(
        frame.get(COL_TEXT, repeat("", n)),
        frame.get(COL_FINAL_ENTITIES, repeat(None, n)),
        frame.get(COL_DETECTED_CLAIMS, repeat(None, n)),
        views,
        candidate_evidence(frame),
        strict=True,
    )
    for text, raw, cell, view, (_, discarded) in cells:
        original = DetectionClaims.from_cells(raw, view)
        if discarded:
            original = replace(original, discarded=discarded)
        claims = (original,) if cell is None else (original, DetectionClaims.from_claim_cell(cell))
        yield _IdentifierRow(cell_text(text), claims)


def _call_identifiers(frame: pd.DataFrame, entities: Sequence[EntitiesByValueSchema]) -> tuple[str, ...]:
    """Build the same restrictions for a map workflow called without a route guard."""
    views = (entities[i] if i < len(entities) else None for i in range(len(frame)))
    return _identifier_values(_frame_claims(frame, views))


def _identifier_values(rows: Iterable[_IdentifierRow]) -> tuple[str, ...]:
    """Direct identifiers in source order, then composed names in the same order. Discarded candidates
    restrict as values only. Unlabelled salvage counts when it has two words or an ID-like token.
    """
    values: dict[str, None] = {}
    names: dict[str, None] = {}

    def add(value: str, labels: Sequence[str]) -> None:
        if value and any(_identifying(value, label) for label in labels):
            values.setdefault(value)

    for row in rows:
        for value, labels in row.effective:
            add(value, labels)
        for name in _composed_names(row.text, row.kept):
            names.setdefault(name)
        for claims in row.claims:
            for value, labels in claims.listed:
                add(value, labels)
            for span in claims.spans:
                add(span.value, (span.label,))
            for value, labels in claims.discarded_pairs:
                add(value, labels)
            for value in claims.unlabelled:
                if word_runs(value) >= 2 or _has_id_token(value):
                    values.setdefault(value)
            for name in _composed_names(row.text, claims.spans):
                names.setdefault(name)
    values.update(names)
    return tuple(values)


def _composed_names(text: str, entities: Sequence[EntitySchema]) -> list[str]:
    """``text`` from each ``first_name`` mention's start to the end of a ``last_name`` mention that follows it with
    only whitespace between."""
    # A shorter, covered surname can start at the same offset as a longer one. Neither claim
    # cancels the other. Keep each distinct interval once, in detector order.
    firsts: dict[tuple[int, int], None] = {}
    lasts: dict[int, dict[int, None]] = {}
    for entity in entities:
        span = entity.span_in(text)
        if span is None or text[span.slice] != entity.value:
            continue
        label = label_key(entity.label)
        if label == "first_name":
            firsts[entity.start_position, entity.end_position] = None
        elif label == "last_name":
            lasts.setdefault(entity.start_position, {})[entity.end_position] = None
    names = []
    for start, end in firsts:
        after = end
        while after < len(text) and text[after].isspace():
            after += 1
        if after > end:
            names.extend(text[start:stop] for stop in lasts.get(after, {}))
    return names


def _own_texts(frame: pd.DataFrame) -> list[TextOccurrences] | None:
    """Each row's text for the text rule: ``COL_TEXT`` with the usable spans of its ``COL_FINAL_ENTITIES`` excluded
    (``entity_spans``, as the advisories read them); None when the frame has no text column."""
    if COL_TEXT not in frame.columns:
        return None
    finals = frame[COL_FINAL_ENTITIES] if COL_FINAL_ENTITIES in frame.columns else [None] * len(frame)
    out = []
    for text, raw in zip(frame[COL_TEXT], finals):
        source = text if isinstance(text, str) else ""
        spans = [span for span, _ in entity_spans(source, EntitiesSchema.from_raw(raw).entities) if span is not None]
        out.append(TextOccurrences([(source, spans)]))
    return out


def _first_offsets(raw: object) -> dict[str, int]:
    """Each exact entity value of a row at its first accepted mention's start offset."""
    offsets: dict[str, int] = {}
    for entity in EntitiesSchema.from_raw(raw).entities:
        if entity.value and entity.start_position < offsets.get(entity.value, entity.start_position + 1):
            offsets[entity.value] = entity.start_position
    return offsets


def _fold_replacement_maps(
    maps: list[dict],
    consistency: Literal["record", "run"],
    requested: list[set[str]] | None = None,
    tally: Counter[tuple[str, ...]] | None = None,
    view: SessionView | None = None,
    decisions: list[tuple[Decision, ...]] | None = None,
    spans: list[dict[str, int]] | None = None,
    identifiers: FoldedValues | None = None,
    placed: list[tuple[str, ...]] | None = None,
    texts: Sequence[TextOccurrences] | None = None,
    absent: TextOccurrences | None = None,
) -> list[dict]:
    """Give entries with the same (label, case- and whitespace-folded value) one substitute, re-cased to each original
    (a placeholder is never re-cased).

    ``"record"`` shares within each record; ``"run"`` also gives each key the first record's substitute. A shared
    substitute collides when its folded form equals a value in its record (its map's originals and ``requested``), a
    substitute another key already emitted there, or another key's own proposal; a colliding entry falls back to its own
    substitute. In ``"record"`` mode that fallback is kept unless it equals a value in its record, so two keys of a
    record can share a substitute; otherwise it becomes a placeholder. The first entry of a key fixes the record's
    shared substitute; a later colliding variant falls back for itself only, so a third variant still tries the shared
    one.

    In ``"run"`` mode the fallback also collides with a substitute another key emitted in the record, and a substitute
    emitted for one key anywhere in the run collides for every key of another value, so different values never
    share one (one value under two labels may); placeholders are numbered across the run. A key holding a run-wide
    mapping ignores other keys' proposals, so its run-wide substitute wins over them. When that substitute collides in a
    record and the key falls back, its fallback is checked like any other key's: a key earlier in the record that
    already emitted the same value keeps it, and the holder moves on to a placeholder. Without a ``view``, a key is
    never blocked by another key for the same normalized value (one value under two labels). With one, that holds for
    run-wide substitutes only: a substitute that another key of the call, any label, emitted as a record-local fallback
    cannot become a key's run-wide substitute, and one that another key holds run-wide cannot be a key's record-local
    fallback, in either order.

    When given, ``tally`` counts each fallback as ``(label, step)`` with step ``own``, ``placeholder_taken``
    (``"run"`` only: another key emitted it), ``placeholder_session`` (only the Session's view rules it out) or
    ``placeholder_protected`` (its own proposal folds to a value in its record), plus
    ``("records_with_placeholder",)``.

    With a stable Session's ``view`` (``"run"`` mode only), each key's casing reference in a record is its spelling at
    the earliest accepted mention (``spans``: each exact value's first start offset in the record), ties and values
    without a span broken by exact value; the maps are in target order. That spelling's entry gives the record's shared
    substitute and, when that collides, the key's fallback, so neither the model's entry order nor the detector's return
    order changes which spelling gives a key's substitute or its letter case; between different values that compete for
    one substitute, the model's order still decides on the first call, and a replay keeps that outcome. A key the run
    has not mapped yet takes the Session's assignment for that spelling. A shared
    substitute is re-cased to another spelling only when the re-cased form normalizes to the same value; otherwise it is
    emitted as assigned, and a placeholder for the entry's label is always kept as minted, so only a genuine alternate
    is a fallback. A substitute also collides when the view's ``assigned_to_other_value`` finds it assigned to another
    subject or normalized value, or to a fallback entry; the key's own slot and the same normalized value under any
    other label do not count, so a value under two labels can keep one substitute. A record-local fallback also collides
    when the view's ``assigned_elsewhere`` finds it assigned to any other slot, the same value's other labels included,
    since the Session then holds it as a fallback too. Unless it is the key's own held substitute, it also collides when
    it is a value the Session holds. A placeholder is never one the Session assigns to another key. ``decisions`` then
    gets one tuple per map: a decision for each key first used in that map, holding the key's run-wide substitute, and
    one for each record-local substitute not marked before, under the fallback subject and keyed by that substitute, so
    later calls treat it as taken.

    ``identifiers`` (``_call_identifiers``) are values of the call's records that no substitute may hold: a substitute,
    as rendered, that holds one of them as a whole word, case and accents folded (``FoldedValues.holds``), collides in
    both modes, and its fallback becomes a placeholder with cause ``protected`` when it holds one too. This keeps a
    record from being given another record's full name or identifier.

    ``texts`` (one per map, ``_own_texts``) apply the text rule: a substitute that occurs in its record's text outside
    every detected span (``TextOccurrences.outside``) collides like a value of the record, in both modes, and a
    fallback that occurs there too becomes a placeholder with cause ``protected``. ``absent`` (the texts of the call's
    Records missing from detector output, nothing excluded) does the same for every record. Only a placeholder this
    fold minted is exempt.

    When given, ``placed`` gets one tuple per map: the placeholders this fold minted that the map's entries hold, each
    once. In ``"run"`` mode (a stable Session's too) that is whichever record minted them; in ``"record"`` mode, where
    numbering restarts per record, only the record's own, so a later record's equal proposal is not placed. It is the record of where Substitute placed a placeholder; a placeholder-shaped
    proposal or input value is never in it.
    """
    run_wide: dict[tuple[str, str], tuple[str, str]] = {}
    taken: dict[str, set[tuple[str, str]]] = {}
    decided: set[tuple[str, str]] = set()
    marked: set[tuple[str, str]] = set()  # (label, normalized record-local substitute)
    run_placeholders: Counter[str] = Counter()
    folded: list[dict] = []

    def held(key: tuple[str, str], own: tuple[str, str]) -> tuple[str, str]:
        if view is not None and key not in run_wide and (assigned := view.lookup((BY_VALUE, *key))) is not None:
            run_wide[key] = (own[0], assigned)
        return run_wide.get(key, own)

    # Under a view, what the call emitted so far, by normalized substitute: each key's own run-wide substitute
    # (``emitted_stable``) and its record-local fallbacks (``emitted_local``). A substitute is one of the two, never both, whatever
    # the label: the Session holds a fallback against every other slot.
    emitted_stable: dict[str, set[tuple[str, str]]] = {}
    emitted_local: dict[str, set[tuple[str, str]]] = {}

    minted: set[str] = set()  # the placeholders this fold minted (``_collision_safe_synthetic``)

    def foreign(synthetic: str) -> bool:
        """Whether ``synthetic`` holds a value of the call's ``identifiers``. Only a placeholder this fold minted is
        exempt: a placeholder-shaped proposal or held value is checked like any other."""
        return identifiers is not None and synthetic not in minted and identifiers.holds(synthetic)

    def collides_in_view(value: str, key: tuple[str, str], *, fixes: bool) -> bool:
        """Whether the run-wide view holds ``value`` for another slot, or holds it as an original that ``key`` does
        not already own as its substitute."""
        if view is None:
            return False
        holding = key in run_wide and _fold(run_wide[key][1]) == value
        slot = (BY_VALUE, *key)
        # A record-local fallback must not be any other slot's assignment, the same value's other labels included.
        elsewhere = view.assigned_to_other_value(value, slot) if fixes else view.assigned_elsewhere(value, slot)
        return elsewhere or (not holding and view.is_original(value))

    def across_labels(value: str, key: tuple[str, str], *, fixes: bool) -> bool:
        """Whether another key of the call, any label, holds ``value`` the other way: as a fallback when it would
        become ``key``'s run-wide substitute (``fixes``), as its run-wide substitute when it would be a fallback."""
        return any(other != key for other in (emitted_local if fixes else emitted_stable).get(value, ()))

    for index, raw in enumerate(maps):
        text = texts[index] if texts is not None else None

        def in_text(synthetic: str, text: TextOccurrences | None = text) -> bool:
            """Whether the record's text holds ``synthetic`` outside every detected span, or a missing Record's text
            holds it; a minted placeholder never."""
            if synthetic in minted:
                return False
            return (text is not None and text.outside(synthetic)) or (absent is not None and absent.outside(synthetic))

        keyed = [((e["label"], _fold(e["original"])), e) for e in raw.get("replacements", [])]
        originals = {key[1] for key, _ in keyed} | {_fold(v) for v in (requested[index] if requested else ())}
        proposed: dict[str, set[tuple[str, str]]] = {}
        for key, entry in keyed:
            proposed.setdefault(_fold(entry["synthetic"]), set()).add(key)
        emitted: dict[str, set[tuple[str, str]]] = {}

        def collides(value: str, key: tuple[str, str], *, shared: bool, fixes: bool = True) -> bool:
            rivals = proposed.get(value, set()) if shared and key not in run_wide else set()
            others = rivals | emitted.get(value, set()) | taken.get(value, set())
            blocked = any(other[1] != key[1] for other in others)
            if view is not None:
                blocked = blocked or across_labels(value, key, fixes=fixes)
            return value in originals or blocked or collides_in_view(value, key, fixes=fixes)

        reference: dict[tuple[str, str], tuple[str, str]] = {}
        if view is not None:
            offsets = spans[index] if spans is not None else {}
            for key, entry in sorted(keyed, key=lambda ke: (offsets.get(ke[1]["original"], inf), ke[1]["original"])):
                reference.setdefault(key, (entry["original"], entry["synthetic"]))

        def render(source: tuple[str, str], entry: dict) -> str:
            recased = _recase(source[1], like=entry["original"], source=source[0])
            if view is None:
                return recased
            if is_placeholder(entry["label"], source[1]) or _fold(recased) != _fold(source[1]):
                return source[1]
            return recased

        record: dict[tuple[str, str], tuple[str, str]] = {}
        placeholders: Counter[str] = run_placeholders if consistency == "run" else Counter()
        used = 0
        row_minted: set[str] = set()  # minted for this record; record mode numbers placeholders per record
        out = []
        for key, entry in keyed:
            own = (entry["original"], entry["synthetic"])
            first = key not in record
            source = record.setdefault(key, held(key, reference.get(key, own)))
            synthetic = render(source, entry)
            if collides(_fold(synthetic), key, shared=True) or foreign(synthetic) or in_text(synthetic):
                step = "own" if entry["synthetic"] != synthetic else None
                source = own
                synthetic = entry["synthetic"]
                if view is not None and first and key in reference:
                    # The key's fallback in this record is its reference spelling's proposal, not the proposal of
                    # whichever spelling the model listed first.
                    source = reference[key]
                    synthetic = render(source, entry)
                value = _fold(synthetic)
                # The fallback becomes the key's run-wide substitute only when the key has none yet.
                fixes = first and key not in run_wide
                refused = value in originals or foreign(synthetic) or in_text(synthetic)
                if refused or (consistency == "run" and collides(value, key, shared=False, fixes=fixes)):
                    rival = any(other[1] != key[1] for other in emitted.get(value, set()) | taken.get(value, set()))
                    rival = rival or (view is not None and across_labels(value, key, fixes=fixes))
                    cause = "protected" if refused else "taken" if rival else "session"
                    step = f"placeholder_{cause}"
                    if tally is not None:
                        _count_refusal(tally, synthetic, foreign, text, absent)
                    placeholders[entry["label"]] += 1
                    used += 1
                    protected: tuple[Container[str], ...] = (originals, proposed, emitted, taken)
                    if view is not None:
                        protected = (*protected, _AssignedElsewhere(view, (BY_VALUE, *key)))
                    synthetic = _collision_safe_synthetic(
                        entry["label"], index=placeholders[entry["label"]], protected_original_values=protected
                    )
                    minted.add(synthetic)
                    row_minted.add(synthetic)
                    source = (entry["original"], synthetic)
                if first:
                    record[key] = source
                if tally is not None and step:
                    tally[(entry["label"], step)] += 1
            emitted.setdefault(_fold(synthetic), set()).add(key)
            if view is not None:
                emitted_value = _fold(synthetic)
                is_shared = emitted_value == _fold(run_wide.get(key, record[key])[1])
                (emitted_stable if is_shared else emitted_local).setdefault(emitted_value, set()).add(key)
            out.append({**entry, "synthetic": synthetic})
        if used and tally is not None:
            tally[("records_with_placeholder",)] += 1
        if used:
            logger.warning("Replacement map used placeholder substitutes to avoid collisions; replaced=%d", used)
        if consistency == "run":
            for key, source in record.items():
                run_wide.setdefault(key, source)
            for value, keys in emitted.items():
                taken.setdefault(value, set()).update(keys)
        if decisions is not None and view is not None:
            fresh = [key for key in record if key not in decided]
            row = [Decision((BY_VALUE, *key), run_wide[key][1]) for key in fresh]
            decided.update(fresh)
            for key, entry in zip((k for k, _ in keyed), out):
                local = (key[0], _fold(entry["synthetic"]))
                if local[1] != _fold(run_wide[key][1]) and local not in marked:
                    row.append(Decision((FALLBACK, *local), local[1]))
                    marked.add(local)
            decisions.append(tuple(row))
        if placed is not None:
            ours = minted if consistency == "run" else row_minted
            placed.append(tuple(dict.fromkeys(e["synthetic"] for e in out if e["synthetic"] in ours)))
        folded.append({**raw, "replacements": out})
    return folded


# The prefix of the fold tally's count keys: three items, so no (label, step) key of two can take one, whatever the
# label.
_REFUSAL_KEY = ("", "refusal")


def _count_refusal(
    tally: Counter[tuple[str, ...]],
    candidate: str,
    foreign: Callable[[str], bool],
    text: TextOccurrences | None,
    absent: TextOccurrences | None,
) -> None:
    """Count one placeholder of the pair fold by its candidate's first cause, claims (``foreign``), own_text,
    missing_row, else other, and once as overlap when more than one of the first three hold; with
    ``substitute_placeholders_after_redraw``, since the pair path sends no redraw."""
    claims = foreign(candidate)
    own = text is not None and text.outside(candidate)
    missing = absent is not None and absent.outside(candidate)
    first = "claims" if claims else "own_text" if own else "missing_row" if missing else "other"
    tally[(*_REFUSAL_KEY, f"substitute_refusals_{first}")] += 1
    tally[(*_REFUSAL_KEY, "substitute_refusals_overlap")] += claims + own + missing > 1
    tally[(*_REFUSAL_KEY, "substitute_placeholders_after_redraw")] += 1


def _requested_values(parsed: EntitiesByValueSchema) -> set[str]:
    return {entity.value for entity in parsed.entities_by_value if entity.value}


def _enrich_entities_for_template(parsed: EntitiesByValueSchema) -> list[dict[str, str | list[str]]]:
    """Add ``labels_str`` for Jinja template rendering."""
    return [{"value": e.value, "labels": e.labels, "labels_str": ", ".join(e.labels)} for e in parsed.entities_by_value]


def _create_entity_examples(parsed: EntitiesByValueSchema) -> str:
    labels: set[str] = set()
    for entity in parsed.entities_by_value:
        labels.update(label for label in entity.labels if label)
    if not labels:
        return ""
    examples = {
        label: _EXAMPLE_LOOKUP.get(label, "(generate realistic synthetic replacement)") for label in sorted(labels)
    }
    return json.dumps(examples, ensure_ascii=True)


def _filter_replacement_map_to_input_entities(
    *,
    raw_map: object,
    parsed_entities: EntitiesByValueSchema,
    retry_unfilled: bool = False,
) -> dict[str, list[dict[str, str]]]:
    """Keep the returned entries that answer a requested pair, each under the requested original.

    A returned entry answers a requested pair when its label is the same and its original is the same value under
    ``_fold`` (``anonymizer.folds.value_key``): the fold ``_fold_replacement_maps`` uses to give spellings of a value
    one substitute, so a model that writes a requested line break, tab or run of spaces as one space, or changes its
    letter case, still answers it. The emitted entry holds the requested spelling, so Replace finds the span. An
    entry whose original is the requested spelling exactly answers that pair before any folded one; otherwise the
    first returned entry for the folded value answers it. Requested values that differ only under the fold are one
    value: one returned entry answers each of them, and ``_fold_replacement_maps`` gives them one substitute anyway.
    Collisions between a substitute and a value are left to ``_fold_replacement_maps``.

    With ``retry_unfilled`` (Substitute), an unfilled pair is left for the caller's retry. Without it (the Rewrite
    path), an unfilled pair takes the same value's substitute under another label, else an entry with the exact same
    original under any label.
    """
    if isinstance(raw_map, BaseModel):
        raw_map = raw_map.model_dump(mode="python")
    if not isinstance(raw_map, dict):
        logger.warning(
            "Replacement map has unexpected type.",
        )
        return {"replacements": []}

    parsed_map = EntityReplacementMapSchema.model_validate(raw_map)

    allowed_pairs = entity_pairs(parsed_entities)
    answered_exactly = {(entry.original, entry.label) for entry in parsed_map.replacements} & allowed_pairs
    by_folded: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for value, label in sorted(allowed_pairs):
        by_folded.setdefault((_fold(value), label), []).append((value, label))
    filtered: list[dict[str, str]] = []
    filled: dict[tuple[str, str], str] = {}
    reconciled = 0
    for replacement in parsed_map.replacements:
        own = (replacement.original, replacement.label)
        siblings = by_folded.get((_fold(replacement.original), replacement.label), ())
        keys = [own] if own in allowed_pairs else []
        keys += [key for key in siblings if key not in answered_exactly]
        for key in keys:
            if key in filled:
                continue
            reconciled += key != own
            filled[key] = replacement.synthetic
            filtered.append({"original": key[0], "label": key[1], "synthetic": replacement.synthetic})
    if not retry_unfilled:
        # Rewrite path only; Substitute retries an unfilled pair instead. An unfilled pair (the model echoed joined
        # labels, or returned one entry for a value detected under several labels) takes the substitute of the same
        # value under another label, else the first entry with the exact same original under any label. It keeps the
        # requested original and label, since Replace resolves by the exact pair first.
        by_original: dict[str, str] = {}
        for replacement in parsed_map.replacements:
            by_original.setdefault(replacement.original, replacement.synthetic)
        for entity in parsed_entities.entities_by_value:
            same_value = next(
                (filled[(entity.value, lb)] for lb in entity.labels if (entity.value, lb) in filled), None
            )
            for label in entity.labels:
                if not (entity.value and label) or (entity.value, label) in filled:
                    continue
                synthetic = same_value or by_original.get(entity.value)
                if synthetic is not None:
                    filled[(entity.value, label)] = synthetic
                    filtered.append({"original": entity.value, "label": label, "synthetic": synthetic})

    if reconciled:
        # Count only: with entity_labels unset, a label may be model-written text.
        logger.debug("Replacement map matched folded originals; reconciled=%d", reconciled)
    if logger.isEnabledFor(logging.DEBUG):
        raw_pairs = {(r.original, r.label) for r in parsed_map.replacements}
        filtered_pairs = {(f["original"], f["label"]) for f in filtered}
        unrequested_labels = Counter(label for _, label in (raw_pairs - allowed_pairs))
        unfilled_labels = Counter(label for _, label in (allowed_pairs - filtered_pairs))
        logger.debug(
            "Replacement map: requested=%d raw=%d filtered=%d unrequested=%d unfilled=%d",
            len(allowed_pairs),
            len(parsed_map.replacements),
            len(filtered),
            sum(unrequested_labels.values()),
            sum(unfilled_labels.values()),
        )
    if not filtered and allowed_pairs:
        logger.warning(
            "Replacement map empty after filtering; requested=%d raw=%d",
            len(allowed_pairs),
            len(parsed_map.replacements),
        )
    return {"replacements": filtered}


class _AssignedElsewhere:
    """A Session view as a protected container: the values it assigns to a slot other than ``slot``, and every
    original value it holds, so a new placeholder never equals what an earlier call replaced."""

    __slots__ = ("_slot", "_view")

    def __init__(self, view: SessionView, slot: Slot) -> None:
        self._view, self._slot = view, slot

    def __contains__(self, value: object) -> bool:
        return isinstance(value, str) and (
            self._view.assigned_elsewhere(value, self._slot) or self._view.is_original(value)
        )


def _placeholder_prefix(label: str) -> str:
    return f"[SUBSTITUTE_{_label_token(label)}_"


def is_placeholder(label: str, synthetic: str) -> bool:
    """Whether ``synthetic`` has the shape of a placeholder for ``label`` (``[SUBSTITUTE_<LABEL>_<digits>]``), in any
    case (the fold re-cases a substitute to each variant of its original). The shape is looser than what
    ``_collision_safe_synthetic`` mints: any ``str.isdigit`` digits are accepted, including a leading zero."""
    prefix, folded = _placeholder_prefix(label).casefold(), synthetic.casefold()
    return folded.startswith(prefix) and folded.endswith("]") and folded[len(prefix) : -1].isdigit()


def placeholder_in_text(text: str, replacement_map: object, *, shaping_labels: tuple[str, ...] = ()) -> bool:
    """Whether ``text`` holds a placeholder substitute of the row's replacement map; ``False`` without a map.

    A placeholder stands in for a substitute that collided with a value in the record. It leaks nothing, so the row
    stays met, but text that carries one needs review. The match is loose: any case, brackets optional, ``_``, ``-``
    or one space between words, and the separator before the number optional. The number is required.
    """
    payload = normalize_payload(replacement_map)
    entries = payload.get("replacements") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        return False
    folded = text.casefold()
    return any(
        _placeholder_pattern(entry["synthetic"]).search(folded)
        for i, entry in enumerate(entries)
        if isinstance(entry, dict)
        and isinstance(entry.get("label"), str)
        and isinstance(entry.get("synthetic"), str)
        and (
            is_placeholder(entry["label"], entry["synthetic"])
            or (i < len(shaping_labels) and is_placeholder(shaping_labels[i], entry["synthetic"]))
        )
    )


def _placeholder_pattern(placeholder: str) -> re.Pattern[str]:
    """The loose casefolded pattern of ``placeholder``, an ``is_placeholder`` substitute. Its words are the minted
    token's own, split at each ``_`` with empty items kept, so a label's punctuation runs match as minted."""
    token, number = placeholder.casefold()[1:-1].rsplit("_", 1)
    number = re.escape(number)
    separator = r"[_\- ]"
    body = separator.join(re.escape(word) for word in token.split("_"))
    return re.compile(rf"(?<![^\W_]){body}{separator}?{number}(?!\d)")


def _collision_safe_synthetic(label: str, *, index: int, protected_original_values: tuple[Container[str], ...]) -> str:
    prefix = _placeholder_prefix(label)
    while True:
        candidate = f"{prefix}{index}]"
        if not any(_fold(candidate) in values for values in protected_original_values):
            return candidate
        index += 1


_ENTITY_HEADING = "Entities to replace:"
_ENTITY_LINE = '- "{{ entity.value }}" ({{ entity.labels_str }})'
_SLOT_HEADING = "Entities to replace (answer each one by its id):"
_SLOT_LINE = '- {{ entity.id }} "{{ entity.value }}" ({{ entity.labels_str }})'
# The redraw's instruction: a new value for each listed entity, none of the named values.
_REDRAW_BLOCK = (
    "\nGenerate a new replacement for each entity listed below. Do not use any of these values, in any letter case:\n"
    "{%- for value in " + COL_SLOT_REDRAW_FORBIDDEN + " %}\n- {{ value }}{%- endfor %}\n"
)


def _get_replacement_mapping_prompt(
    *,
    entities_column: str,
    instructions: str | None = None,
    retry: bool = False,
    entity_heading: str = _ENTITY_HEADING,
    entity_line: str = _ENTITY_LINE,
    redraw: bool = False,
) -> str:
    """The replacement-map prompt; the per-slot request changes only ``entity_heading`` and ``entity_line``. The
    redraw (``redraw``, per-slot only) asks again for the listed entities and names the values it must not use
    (``COL_SLOT_REDRAW_FORBIDDEN``); it says nothing of why."""
    # DataDesigner renders this prompt as Jinja; the user's text is wrapped so it is sent as written.
    instruction_block = f"\nAdditional instructions: {jinja_literal(instructions)}\n" if instructions else ""
    prompt = """Generate synthetic replacements for sensitive entities. ONE value per entity, used consistently.
<<INSTRUCTION_BLOCK>><<RETRY_BLOCK>>

The replacements must:
   - prevent re-identification
   - remain plausible in context
   - match the grammatical role of the original value
    (e.g., verbs remain verbs, nouns remain nouns)
   - be of the same class label as the original

The replacements must NOT:
   - be a synonym or near-synonym of the original value
   - be a closely related specialization of the same role

Prefer replacements that shift the concept to a different but plausible value within a related domain, \
or a nearby role that is clearly distinct from the original.
Avoid overly broad or vague generalizations.

Examples of bad replacements that are too close in meaning:
"mentor" -> "advisor"
"schoolteacher" -> "educator"

Example of a good replacement that shifts subfields:
"costume designer" -> "set designer"

Context: {{ tagged_text }}

<<ENTITY_HEADING>>
{%- for entity in <<ENTITIES_COLUMN>> %}
<<ENTITY_LINE>>
{%- endfor %}

Examples: {{ <<ENTITY_EXAMPLES_COLUMN>> }}

Rules:
1. Related entities must stay consistent:
   - Geographic: city/state/zip must match (Portland→Austin, Oregon→Texas, 97201→78701)
   - Personal: name/email must match (Sarah Chen→Michael Torres, sarah.chen@x.com→michael.torres@x.com)
   - Organizational: company/domain must match (Acme Corp→TechStart, acme.com→techstart.com)
   - Temporal: age/birthdate must match (DOB 1989-05-15→1985-03-20, age 35→39)
   - Contact: phone country code/country must match (+1→+44, USA→UK)

2. Preserve wildcards and patterns:
   - CHANGE concrete parts, KEEP wildcards (* % ?) in same positions
   - "10.0.*.*" → "192.168.*.*" (changed 10.0, kept *.*)
   - "file_*.log" → "output_*.log" (changed file, kept *)
   - "user_%@%.com" → "person_%@%.net" (changed user/com, kept %@%)
   - DON'T return original unchanged! Change the non-wildcard parts

3. Maintain format and type:
   - Same structure, length patterns, character types
   - Same demographic characteristics (Indian name → Indian name)
   - Do not add new words that were not present in the original span.
     Match the structural pattern of the span.

4. Fit the surrounding text naturally:
   - Check that the synthetic value reads correctly with the words immediately before and after it in the original text.

5. When replacing geographic locations, keep the replacements within
   a coherent region so that travel routes and residences remain plausible.

6. Keep replacements valid in their surrounding structure, including dictionary keys.
   Do not introduce duplicate keys or change value types.

CRITICAL: Every replacement must differ from its original, and distinct original values
must not collapse to the same replacement.

Before generating replacements, verify:
   - That each new_value is clearly different in meaning from the original and is not a synonym or simple rewording.
   - That all geographic replacements remain mutually consistent (cities belong to the replaced state/region, and travel routes remain plausible).
"""
    return substitute_placeholders(
        prompt,
        {
            "<<INSTRUCTION_BLOCK>>": instruction_block,
            "<<RETRY_BLOCK>>": (
                _REDRAW_BLOCK
                if redraw
                else "\nThis is the one retry for missing mappings. Generate mappings only for the entities listed below. "
                "Keep them consistent with these accepted mappings; do not change the accepted values:\n"
                + _jinja(COL_REPLACEMENT_RETRY_CONTEXT)
                + "\n"
                if retry
                else ""
            ),
            "<<ENTITY_HEADING>>": entity_heading,
            "<<ENTITIES_COLUMN>>": entities_column,
            "<<ENTITY_LINE>>": entity_line,
            "<<ENTITY_EXAMPLES_COLUMN>>": COL_ENTITY_EXAMPLES,
        },
    )


_EXAMPLE_LOOKUP: dict[str, str] = {
    label: f"(e.g. {', '.join(examples)})" for label, examples in ENTITY_LABEL_EXAMPLES.items()
}
