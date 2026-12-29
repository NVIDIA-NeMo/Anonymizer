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
over the whole frame (DataDesigner batches it); a row DataDesigner dropped gets no output and fails at that step.

- Record mode (no stable Session): the step reads each row's mentions, asks once per slot by alias
  (``generate_slot_assignments``), plans each mention's use (``occurrence_plan``) and emits the ``uses`` with their
  projection as the row's ``replacement_map``. A refused proposal gets a placeholder. ``replace`` applies the uses per
  mention, and ``verify-patches`` checks them with ``occurrence_plan.check`` and ``check_answers``.
- Under a stable Session (``consistency="session"`` included): the step returns each row's folded pair map from
  ``generate_validated_maps``, ``replace`` reads it from its ``replacement_map`` input, and the patch verifier reads
  that map, as for the local strategies.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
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
from anonymizer.engine.detection.detect_step import (
    DetectState,
    accepted_mentions,
    detect_step,
    dropped_claims,
    missing,
)
from anonymizer.engine.detection.result import DetectionFrame, _build_entities_by_value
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
from anonymizer.engine.graph_core.session import BY_VALUE, Decision, Session, SessionView, Slot
from anonymizer.engine.graph_core.session import normalize as _fold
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
    _AssignedElsewhere,
    _call_identifiers,
    _case_copies,
    _collision_safe_synthetic,
    _requested_values,
    answered_positions,
    is_placeholder,
    placeholder_in_text,
)
from anonymizer.engine.replace.occurrence_plan import (
    Basis,
    Binding,
    ProposalRequest,
    Use,
    adjacent_refusals,
    bind,
    check,
    check_answers,
    first_label,
    identifier_hits,
    mention_text,
    plan_uses,
    slot_of,
    values_in,
)
from anonymizer.engine.replace.replace_runner import ReplacementResult, _drop_malformed_entities
from anonymizer.engine.replace.strategies import (
    ReplacementApplication,
    _build_local_replacement_map,
    _parse_replacements,
    apply_replacements_to_spans,
)
from anonymizer.engine.replace.substitute_text import _recase
from anonymizer.engine.row_partitioning import cell_text, resolve_source_positions
from anonymizer.engine.schemas import EntitiesByValueSchema, EntitiesSchema, EntitySchema
from anonymizer.engine.value_matching import FoldedValues, Leftover, MatchMode, count_values, format_cause
from anonymizer.interface.errors import InvalidInputError
from anonymizer.logging import ProgressTracker
from anonymizer.measurement import record_stage, stage_timer

logger = logging.getLogger("anonymizer")

REPLACEMENT_MAP = OperationIO("replacement_map", register_plain_kind("replacement-map"))
REPLACEMENT_APPLICATION = OperationIO("application", register_plain_kind("replacement-application"))
SLOT_USES = OperationIO("uses", register_plain_kind("slot-uses"))

# What record mode does with a refused proposal: a placeholder, counted under the cause the pair fold (``_fold_replacement_maps``) uses.
_PLACEHOLDER_CAUSES = {
    "original_value": "protected",
    "foreign_identifier": "protected",
    "substitute_taken": "taken",
    "held_elsewhere": "session",
    "adjacent_identifier": "composed",
}
_RECORD_BASES: frozenset[str] = frozenset({"proposal", "placeholder"})  # the only bases record mode makes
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
    inventory: list[FoldedValues] = []
    map_step = _map_step(session)(
        llm_workflow,
        replace_method,
        map_arguments,
        failures,
        lambda target: (dataframe, target),
        placeholders,
        inventory,
        lambda target: _call_inventory(dataframe, at, every, dropped),
    )
    graph = _lower(dataframe, COL_TEXT, COL_FINAL_ENTITIES)
    result = _protect_rows(
        graph,
        "substitute",
        None,
        False,
        map_step,
        session=session,
        inventory=inventory,
        label_rule=label_rule(Substitute()),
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


def _map_step(session: Session | None) -> Callable[..., Operation]:
    """The Substitute map step for ``session``: the pair map under a stable Session, else record mode's slot step."""
    return _substitute_map_step if session is not None and session.mode.stable_replacements else _slot_map_step


def _slot_map_step(
    llm_workflow: LlmReplaceWorkflow,
    replace_method: Substitute,
    map_arguments: dict[str, Any],
    failures: list[FailedRecord],
    frame: Callable[[tuple[Datum, ...]], tuple[pd.DataFrame, Sequence[Datum]]],
    placeholders: Counter[str],
    inventory: list[FoldedValues] | None = None,
    restrict: Callable[[tuple[Datum, ...]], tuple[str, ...]] | None = None,
) -> Operation:
    """Record mode's map step: one ``generate_slot_assignments`` call over ``frame(target)``'s rows, with each row's
    mentions bound to no identity (record scope), then ``plan_uses`` over the rows it answered, under the call's
    identifier set (``_call_identifiers`` over every row of the frame, as the pair fold builds it). Each answered row's
    outputs are its ``uses`` and their projection as its ``replacement_map``; a row it did not answer gets none. The
    identifier set is appended to ``inventory``, which the patch verifier reads in the host."""

    def generate_uses(target: tuple[Datum, ...], mentions: tuple[tuple[Mention, ...], ...]) -> list[Any]:
        source, owners = frame(target)
        by_datum = dict(zip(target, mentions))
        by_value = _entities_by_value(source)
        planned = [m for owner in owners for m in by_datum.get(owner, ())]
        bindings = bind(planned, (), "record")
        if COL_FINAL_ENTITIES in source:
            for owner, entities, raw in zip(owners, by_value, source[COL_FINAL_ENTITIES]):
                copies = _case_copies(entities, raw)
                for m in by_datum.get(owner, ()):
                    if (mention_text(m), m.label) in copies:
                        bindings[m] = dataclasses.replace(bindings[m], case_copy=True)
        result = llm_workflow.generate_slot_assignments(
            source.copy(),
            targets=owners,
            mentions=planned,
            bindings=bindings,
            instructions=replace_method.instructions,
            **map_arguments,
        )
        failures.extend(result.failed_records)
        # The call's one inventory (``_call_inventory``): rows withheld or dropped before this step restrict it too.
        identifiers = FoldedValues(restrict(target) if restrict is not None else _call_identifiers(source, by_value))
        if inventory is not None:
            inventory.append(identifiers)
        # Each Record's values as the pair fold reads them (``_requested_values``), mentioned or not.
        listed = {owner: _requested_values(cell) for owner, cell in zip(owners, by_value)}
        kept = [owners[position] for position in result.source_positions]
        planned = [m for datum in kept for m in by_datum.get(datum, ())]
        uses, unresolved, _ = plan_uses(
            kept, planned, bindings, result.answered, call_identifiers=identifiers, listed=listed
        )
        tally: Counter[tuple[str, str]] = Counter()
        with stage_timer("LlmReplaceWorkflow.fold", consistency="record", input_row_count=len(kept)) as fields:
            outputs = {
                datum: _record_outputs(
                    by_datum.get(datum, ()), bindings, uses, unresolved, answered, tally, identifiers, listed[datum]
                )
                for datum, answered in zip(kept, result.answered)
            }
            fields["entry_count"] = sum(
                len(o["replacement_map"]["replacements"]) for o in outputs.values() if isinstance(o, dict)
            )
            fields["records_with_placeholder"] = sum(
                any(u["basis"] == "placeholder" for u in o["uses"]["uses"])
                for o in outputs.values()
                if isinstance(o, dict)
            )
            fallbacks: dict[str, dict[str, int]] = {}
            for (label, step), n in sorted(tally.items()):
                fallbacks.setdefault(label, {})[step] = n
                placeholders[step.removeprefix("placeholder_")] += n
            fields["fallback_counts"] = fallbacks
        return [outputs.get(datum) for datum in target]

    return Operation.phase_scoped(
        "substitute-map",
        generate_uses,
        (TARGET, MENTIONS),
        (REPLACEMENT_MAP, SLOT_USES, PLACEHOLDERS),
        Requests.opaque(),
    )


def _adjacent_placeholders(
    replacement_map: dict[str, Any], mentions: Sequence[Mention], identifiers: FoldedValues, view: SessionView | None
) -> tuple[str, ...]:
    """Under a stable Session, give a row's map entry a placeholder when its substitute, beside another substitute or
    kept text, spells a call identifier (``adjacent_refusals``, keyed by the entry's original and label). The entry is
    changed in ``replacement_map`` only: the row's decisions keep the Session's assignment, so the refusal stays local
    to this Record. Returns the placeholders minted, one per refused entry, counted under the cause ``composed``."""
    entries = replacement_map.get("replacements", [])
    # A key is the entry's value as the Session folds it and its label, so every spelling of a refused value takes the
    # one placeholder (a map keeps one entry per spelling, each with the value's substitute recased).
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for e in entries:
        by_key.setdefault((_fold(e["original"]), e["label"]), []).append(e)
    by_text = {_fold(e["original"]): (_fold(e["original"]), e["label"]) for e in entries}
    ordered = sorted(mentions, key=lambda m: m.span.start)
    values: dict[Mention, str] = {}
    keys: dict[Mention, tuple[str, str]] = {}
    for m in ordered:
        key = (_fold(mention_text(m)), m.label)
        key = key if key in by_key else by_text.get(key[0])
        if key is not None:
            original = mention_text(m)
            group = by_key[key]
            entry = next((e for e in group if e["original"] == original), group[0])
            values[m], keys[m] = entry["synthetic"], key
    fixed = {key for key, group in by_key.items() if any(is_placeholder(key[1], e["synthetic"]) for e in group)}
    protected: set[str] = {_fold(e["original"]) for e in entries} | {_fold(e["synthetic"]) for e in entries}

    def mint(key: tuple[str, str]) -> str:
        label = key[1]
        index = 1 + len(
            {e["synthetic"] for e in entries if e["label"] == label and is_placeholder(label, e["synthetic"])}
        )
        guards: tuple[Any, ...] = (protected,)
        if view is not None:
            guards = (*guards, _AssignedElsewhere(view, (BY_VALUE, label, key[0])))
        token = _collision_safe_synthetic(label, index=index, protected_original_values=guards)
        protected.add(_fold(token))
        for entry in by_key[key]:
            entry["synthetic"] = token
        return token

    source = ordered[0].datum.text if ordered else ""
    minted: list[str] = []

    def mint_and_record(key: tuple[str, str]) -> str:
        minted.append(mint(key))
        return minted[-1]

    adjacent_refusals(source, ordered, values, keys, identifiers, mint_and_record, fixed)
    return tuple(minted)


def _record_outputs(
    mentions: Sequence[Mention],
    bindings: Mapping[Mention, Binding],
    uses: Mapping[Mention, Use],
    unresolved: Mapping[Mention, str],
    answered: tuple[ProposalRequest, Mapping[str, str]],
    tally: Counter[tuple[str, str]],
    identifiers: FoldedValues,
    listed: Iterable[str],
) -> dict[str, Any] | Exception:
    """One answered Record's map-step outputs. Every slot with a refused use gets one placeholder for all its mentions,
    labelled by the slot's ``first_label`` and minted as the pair fold mints one: numbered per label within the Record and
    never equal, folded, to a value of the Record or a use. ``tally`` counts each as ``(label, step)``.

    The verifier re-checks two rules from what the Record's answers spell, each answer as given or rendered in a
    mention's case (as ``plan_uses`` and ``check_answers`` judge it): ``uses["identifiers"]`` holds each stretch of
    such a form that matches a call identifier (``identifiers``), and ``uses["listed"]`` each form that folds to one
    of the Record's ``listed`` values. Both are the answer's own spelling, never the inventory's, so the payload
    holds no text the model did not write for this Record; the verifier's fold matches them as it would the
    originals.

    A third rule is decided here and re-checked there: when the Record's substitutes side by side, or a substitute
    beside kept text, spell a call identifier, the last slot under the match takes a placeholder, and the Record is
    rendered again until no match is left (``adjacent_refusals``). Every mention of that slot takes the placeholder.
    The refusal is local to this Record and is recorded nowhere else: the verifier finds it again from the call's
    identifier set, which stays in the host."""
    ordered = sorted(mentions, key=lambda m: m.span.start)
    if any(unresolved[m] not in _PLACEHOLDER_CAUSES for m in ordered if m in unresolved):
        # A kept Record has every slot answered, so only a refusal can leave a mention without a use.
        return AnonymizerWorkflowError("A Record the map step answered has a mention without a use")
    request, answers = answered
    forms = _answer_forms(request, answers)
    listed_folds = {_fold(value) for value in listed}
    record: dict[Mention, Use] = {m: uses[m] for m in ordered if m in uses}
    slot_mentions: dict[Slot, list[Mention]] = {}
    for m in ordered:
        slot = slot_of(m, bindings[m])
        if slot is None:
            # The map step binds every mention to no identity, so each has a by-value slot; this fails the target.
            return AnonymizerWorkflowError("A Record the map step answered has a mention without a slot")
        slot_mentions.setdefault(slot, []).append(m)
    refused = {slot: unresolved[m] for slot, ms in slot_mentions.items() for m in ms if m in unresolved}
    # Clear of the Record's values and uses, so the token is never refused as an original or a taken substitute;
    # a placeholder is exempt from the call-identifier rule.
    protected = {_fold(mention_text(m)) for m in ordered} | {_fold(use[1]) for use in record.values()}
    protected |= {_fold(value) for value in listed}
    numbers: Counter[str] = Counter()

    def mint(slot: Slot, reason: str) -> str:
        label = first_label(slot_mentions[slot])
        numbers[label] += 1
        token = _collision_safe_synthetic(label, index=numbers[label], protected_original_values=(protected,))
        protected.add(_fold(token))
        tally[(label, f"placeholder_{_PLACEHOLDER_CAUSES[reason]}")] += 1
        record.update({m: (slot, token, "placeholder") for m in slot_mentions[slot]})
        return token

    for slot, reason in refused.items():
        mint(slot, reason)
    # Substitutes side by side, or beside kept text, may together spell another Record's identifier: the last slot
    # under such a match takes a placeholder too, for this Record only, until none is left.
    adjacent_refusals(
        ordered[0].datum.text if ordered else "",
        ordered,
        {m: record[m][1] for m in ordered},
        {m: record[m][0] for m in ordered},
        identifiers,
        lambda slot: mint(slot, "adjacent_identifier"),
        refused.keys(),
    )
    copies = [m.span.start for m in ordered if bindings[m].case_copy]
    return {
        "replacement_map": _projection(ordered, record),
        "uses": {
            "uses": [
                {
                    "start": m.span.start,
                    "end": m.span.end,
                    "label": m.label,
                    "slot": record[m][0][2],
                    "value": record[m][1],
                    "basis": record[m][2],
                }
                for m in ordered
            ],
            "answers": [
                {"id": alias, "slot": slot[2], "shown": shown, "answer": answers[alias]}
                for alias, (slot, _, shown) in request.entries.items()
                if alias in answers
            ],
            **({"case_copies": copies} if copies else {}),
            "identifiers": _answer_identifiers(forms, identifiers),
            "listed": [form for form in forms if _fold(form) in listed_folds],
        },
        # Every placeholder placed in this Record, refused or adjacent: the record ``placeholder_in_text`` reads.
        "placeholders": tuple(dict.fromkeys(record[m][1] for m in ordered if record[m][2] == "placeholder")),
    }


def _answer_forms(request: ProposalRequest, answers: Mapping[str, str]) -> list[str]:
    """Each rendered form of the Record's answers, in request order: the answer as given and recased to each of its
    slot's mentions."""
    return list(
        dict.fromkeys(
            form
            for alias, (_, ms, shown) in request.entries.items()
            if alias in answers
            for form in (answers[alias], *(_recase(answers[alias], like=mention_text(m), source=shown) for m in ms))
        )
    )


def _answer_identifiers(forms: Sequence[str], identifiers: FoldedValues) -> list[str]:
    """The stretches of ``forms`` that match a value of ``identifiers``, as spelled in the form. ``identifiers.held``
    finds the values each form holds in one pass; only those are matched for their spans."""
    found: dict[str, None] = {}
    for form in forms:
        values = identifiers.held(form)
        if not values:
            continue
        for leftover in count_values("", (), form, values=values, mode=MatchMode.FOLDED):
            found.update(dict.fromkeys(form[span.slice] for span in leftover.output_spans))
    return list(found)


def _entities_by_value(frame: pd.DataFrame) -> list[EntitiesByValueSchema]:
    """Each row's by-value view: ``COL_ENTITIES_BY_VALUE``, or, on a frame without it, the view
    ``_build_entities_by_value`` derives from ``COL_FINAL_ENTITIES``, as detection does. It never reads a row as
    holding no values."""
    if COL_ENTITIES_BY_VALUE in frame.columns:
        raws = frame[COL_ENTITIES_BY_VALUE]
    else:
        raws = frame[COL_FINAL_ENTITIES].map(_build_entities_by_value)
    return [EntitiesByValueSchema.from_raw(raw) for raw in raws]


def _projection(mentions: Sequence[Mention], uses: Mapping[Mention, Use]) -> dict[str, list[dict[str, str]]]:
    """The replacement map the uses project to: one entry per distinct (mention text, label, substitute), in mention
    order. It is what ``result.replacement_map(row)``, the placeholder flag, measurement and the judges read."""
    entries = dict.fromkeys((mention_text(m), m.label, uses[m][1]) for m in mentions if m in uses)
    return {"replacements": [{"original": o, "label": label, "synthetic": s} for o, label, s in entries]}


def _record_plan(
    mentions: Sequence[Mention], payload: object
) -> tuple[dict[Mention, Use], dict[Slot, tuple[str, str]]]:
    """A Record's uses and answers as the map step emitted them, keyed by mention and by slot. A use naming no mention,
    or with a basis record mode does not make, is left out; its mention then has no use. ``_record_identifiers``
    reads the payload's call identifiers."""
    raw = payload if isinstance(payload, Mapping) else {}
    by_span = {(m.span.start, m.span.end, m.label): m for m in mentions}
    uses: dict[Mention, Use] = {}
    for u in raw.get("uses", ()):
        m = by_span.get((u.get("start"), u.get("end"), u.get("label")))
        if m is not None and u.get("basis") in _RECORD_BASES:
            basis: Basis = u["basis"]
            uses[m] = ((BY_VALUE, "", str(u.get("slot"))), str(u.get("value")), basis)
    answers = {
        (BY_VALUE, "", str(a.get("slot"))): (str(a.get("answer")), str(a.get("shown"))) for a in raw.get("answers", ())
    }
    return uses, answers


def _record_identifiers(payload: object) -> FoldedValues:
    """The call identifiers the map step recorded for a Record's answers, as the answers spell them
    (``_record_outputs``)."""
    raw = payload.get("identifiers", ()) if isinstance(payload, Mapping) else ()
    return FoldedValues(str(value) for value in raw)


def _record_listed(payload: object) -> list[str]:
    """The answer forms the map step recorded as folding to a value listed for the Record (``_record_outputs``)."""
    raw = payload.get("listed", ()) if isinstance(payload, Mapping) else ()
    return [str(value) for value in raw]


def _substitute_map_step(
    llm_workflow: LlmReplaceWorkflow,
    replace_method: Substitute,
    map_arguments: dict[str, Any],
    failures: list[FailedRecord],
    frame: Callable[[tuple[Datum, ...]], tuple[pd.DataFrame, Sequence[Datum]]],
    placeholders: Counter[str],
    inventory: list[FoldedValues] | None = None,
    restrict: Callable[[tuple[Datum, ...]], tuple[str, ...]] | None = None,
) -> Operation:
    """One ``generate_validated_maps`` call over ``frame(target)``'s frame and the target each of its rows belongs to.

    ``restrict(target)`` is the call's identifiers (``_call_inventory``): rows withheld or dropped before this step
    are never offered, but they still restrict the call's substitutes; the set is appended to ``inventory``. Under a
    stable Session, each row's decisions go out on its target's ``decisions`` output. Each row's placed placeholders
    (``LlmReplaceResult.placeholders``) go out on its ``placeholders`` output."""

    def generate_maps(
        target: tuple[Datum, ...], session: tuple[SessionView, ...], mentions: tuple[tuple[Mention, ...], ...]
    ) -> list[dict[str, Any] | None]:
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
        identifiers = FoldedValues(
            restrict(target) if restrict is not None else _call_identifiers(source, _entities_by_value(source))
        )
        if _stock_maps(llm_workflow):
            stable["identifiers"] = identifiers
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
        entries: list[dict[str, Any]] = [
            {
                "replacement_map": {"replacements": [dict(vars(r)) for r in _parse_replacements(rmap)]},
                "decisions": d,
                "placeholders": p,
            }
            for rmap, d, p in zip(maps, decisions, placed)
        ]
        by_owner = dict(zip(owners, per_target(entries, positions, len(owners))))
        if inventory is not None:
            inventory.append(identifiers)
        view = session[0] if session and session[0].mode.stable_replacements else None
        by_datum = dict(zip(target, mentions))
        for datum, entry in by_owner.items():
            if isinstance(entry, dict):
                minted = _adjacent_placeholders(entry["replacement_map"], by_datum.get(datum, ()), identifiers, view)
                if minted:
                    placeholders["composed"] += len(minted)
                if minted and entry["placeholders"] is not None:
                    # The row's record of placed placeholders holds these too, so ``placeholder_in_text`` sees them.
                    entry["placeholders"] = tuple(dict.fromkeys((*entry["placeholders"], *minted)))
        return [by_owner.get(datum) for datum in target]

    return Operation.phase_scoped(
        "substitute-map",
        generate_maps,
        (TARGET, SESSION, MENTIONS),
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
    binding_graph: ProtectionGraph | None = None,
) -> ReplacementResult:
    """Run ``detect``, the Substitute map step and the per-target replace and verify as one invocation.

    A row the detector drops fails at ``detect`` and blocks the later steps. Output rows are the detection frame's
    rows for the targets that reached the end; a row that fails at a step for any reason other than missing output
    (which that step's workflow already reports) is returned as a failed record naming the step and the reason.
    """
    scope = GraphScope()
    graph = binding_graph or ProtectionGraph(scope, tuple(scope.datum(cell_text(text)) for text in dataframe[COL_TEXT]))
    if binding_graph is not None and tuple(d.text for d in graph.targets) != tuple(
        cell_text(t) for t in dataframe[COL_TEXT]
    ):
        raise InvalidInputError("Expected bound fields in source order.")
    state = DetectState()
    failures, elapsed = state.failures, state.elapsed
    malformed: list[FailedRecord] = []
    dropped: list[DroppedRow] = []
    placeholders: Counter[str] = Counter()
    inventory: list[FoldedValues] = []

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
        map_step = _map_step(session)(
            llm_workflow,
            replace_method,
            map_arguments,
            failures,
            lambda target: _ready_rows(state.detection.frame.dataframe, state.detection.owners, target),
            placeholders,
            inventory,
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
        inventory,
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
    inventory: Sequence[FoldedValues] = (),
    *,
    label_rule: LabelRule | None = None,
) -> ProtectionResult:
    """Run ``replace`` then the patch verifier over every lowered row.

    ``replace`` applies the row's accepted ``mentions``. Each row's map comes from ``map_step``'s
    ``replacement_map`` input when there is one, else from ``build_map`` over those mentions; ``detect_op``, when
    given, runs first and supplies the mentions the graph does not declare. ``inventory`` holds the call identifier
    sets record mode's map step built; the patch verifier reads them in the host, and no row's outputs carry them.
    ``session`` goes to ``prepare`` and ``protect``; under a stable one, a local ``build_map`` decides nothing, so
    ``replace`` returns no decisions.
    ``label_rule`` names the patches whose label spelling the added-value advisories skip (``label_spans``); without
    it nothing is skipped.
    """
    positions = {target: position for position, target in enumerate(graph.targets)}
    local_under_session = map_step is None and session is not None and session.mode.stable_replacements
    by_uses = map_step is not None and SLOT_USES in map_step.outputs  # record-mode Substitute

    def replace_uses(
        text: str, target: Datum, mentions: tuple[Mention, ...], replacement_map: dict[str, Any], uses: dict[str, Any]
    ) -> dict[str, Any]:
        """Apply each mention's use: one edit per mention, on its own span."""
        plan, _ = _record_plan(mentions, uses)
        edits = [Edit(m.span, plan[m][1], m.label) for m in mentions if m in plan]
        skipped = Counter(m.label or "unknown" for m in mentions if m not in plan)
        application = ReplacementApplication(
            len(mentions), len(edits), sum(skipped.values()), dict(sorted(skipped.items()))
        )
        return {
            "text": Edits(text, edits).apply(),
            "replacement_map": replacement_map,
            "application": application.to_metrics(),
        }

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

    def verify_patches(
        text: str,
        source: str,
        mentions: tuple[Mention, ...],
        replacement_map: dict,
        application: dict,
        assess: Assessor,
    ) -> Assessment:
        return _verify_patches(text, source, mentions, replacement_map, application, assess, merged_inventory())

    def verify_slot_uses(
        text: str,
        source: str,
        mentions: tuple[Mention, ...],
        replacement_map: dict,
        uses: dict,
        application: dict,
        assess: Assessor,
    ) -> Assessment:
        return _verify_slot_uses(text, source, mentions, replacement_map, uses, application, assess, merged_inventory())

    merged: dict[int, FoldedValues] = {}  # keyed by how many sets the map step had added

    def merged_inventory() -> FoldedValues:
        """Every identifier set the map step built, as one; rebuilt only when the map step adds one."""
        if len(inventory) == 1:
            return inventory[0]
        if len(inventory) not in merged:
            merged.clear()
            merged[len(inventory)] = FoldedValues(v for identifiers in inventory for v in identifiers.values)
        return merged[len(inventory)]

    replace_outputs: Ports = (TEXT, REPLACEMENT_MAP, REPLACEMENT_APPLICATION)
    if local_under_session:
        replace_outputs += (DECISIONS,)
    replace_inputs: Ports = (TEXT, TARGET, MENTIONS)
    if map_step is not None:
        replace_inputs += (REPLACEMENT_MAP,)
    advisory_inputs: Ports = (TEXT, SOURCE, MENTIONS, REPLACEMENT_MAP)
    verify_inputs = (*advisory_inputs, REPLACEMENT_APPLICATION)
    if by_uses:
        replace_inputs += (SLOT_USES,)
        verify_inputs += (SLOT_USES,)
    operations = (
        Operation("replace", replace_uses if by_uses else replace, replace_inputs, replace_outputs),
        Operation.verifier(
            "verify-patches",
            verify_slot_uses if by_uses else verify_patches,
            verify_inputs,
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
    inventory: FoldedValues = FoldedValues(()),
) -> Assessment:
    """Reconstruct source-plus-patches, one patch per accepted mention, and compare with the candidate. With
    ``inventory`` (a Substitute call's identifier set, held in the host), the candidate must not spell one of its
    values across a placed edit (``identifier_in_output``)."""
    patches = _patches(source, mentions, replacement_map)
    if any(synthetic is None for synthetic in patches):
        return assess(False, "unpatched_mention")
    # The kernel admits only in-range mentions that do not overlap, so these edits always stand together.
    edits = Edits(source, (Edit(m.span, p, m.label) for m, p in zip(mentions, patches) if p is not None))
    satisfied = edits.apply() == text and application.get("skipped_span_count") == 0
    if satisfied and _spells_identifier(source, mentions, edits, text, inventory):
        return assess(False, "identifier_in_output")
    return assess(satisfied, "" if satisfied else "reconstruction_mismatch")


def _spells_identifier(
    source: str, mentions: Sequence[Mention], edits: Edits, text: str, inventory: FoldedValues
) -> bool:
    """Whether ``text`` spells a value of ``inventory`` across one of ``edits`` as placed (the adjacent-identifier
    rule of ``occurrence_plan.check``)."""
    near = values_in(inventory, text)
    if not near:
        return False
    ordered = sorted(mentions, key=lambda m: m.span.start)
    by_span = {m.span: m for m in ordered}
    placed = {by_span[edit.span]: moved for edit, moved in zip(edits, edits.applied()) if edit.span in by_span}
    return bool(identifier_hits(source, ordered, text, placed, near, None))


def _verify_slot_uses(
    text: str,
    source: str,
    mentions: tuple[Mention, ...],
    replacement_map: dict,
    uses: dict,
    application: dict,
    assess: Assessor,
    inventory: FoldedValues | None = None,
) -> Assessment:
    """Record-mode Substitute's ``replacements_applied``, the sibling of ``_verify_patches``: every mention has a
    use (``unpatched_mention``), the uses pass ``occurrence_plan.check`` (coverage, slots, refusals, reconstruction)
    and ``check_answers`` (each proposal is its slot's answer; each placeholder replaces a refused answer and
    carries the slot's first label). ``replacement_map`` is their projection (``projection_mismatch``). Both checks use
    the full call index, or the identifiers recorded for the Record's answers if called in isolation without that
    index. ``inventory`` is the call's identifier
    set, handed over in the host and never part of a row's outputs: ``check`` reads it as its identifiers, so final
    text that spells one across a placed edit is ``identifier_in_output`` whether or not the map step saw it, and
    ``check_answers`` re-renders the answers under it and must find the same slots refused. When no editable slot is
    left under such a match, the finding stands and the row fails ``replacements_applied``. The reason names the
    first finding, never record text."""
    plan, answers = _record_plan(mentions, uses)
    if len(plan) != len(mentions):
        return assess(False, "unpatched_mention")
    ordered = sorted(mentions, key=lambda m: m.span.start)
    bindings = bind(ordered, (), "record")
    copies = set(uses.get("case_copies", ()))
    for m in ordered:
        if m.span.start in copies:
            bindings[m] = dataclasses.replace(bindings[m], case_copy=True)
    edits = {m: Edit(m.span, plan[m][1], m.label) for m in ordered}
    inventory = _record_identifiers(uses) if inventory is None else inventory
    listed = _record_listed(uses)
    near = values_in(inventory, text)
    findings = check(source, ordered, bindings, plan, edits, text, near, call_identifiers=inventory, listed=listed)
    findings += check_answers(
        ordered, bindings, plan, answers, call_identifiers=inventory, listed=listed, identifiers=inventory
    )
    if replacement_map != _projection(ordered, plan):
        findings.append(("projection_mismatch", None))
    if application.get("skipped_span_count") != 0:
        findings.append(("reconstruction_mismatch", None))
    return assess(not findings, findings[0][0] if findings else "")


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
