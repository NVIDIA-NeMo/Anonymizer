# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Redact, Annotate, Hash and Substitute facade routes on the graph kernel.

Each row lowers to one target datum whose exact, non-overlapping entity spans are its mentions. A row is a transform
(``replace``: the 0.4.0 per-row replacement) followed by a verifier (``verify-patches``: one patch per accepted
mention, checked by source-plus-patches reconstruction). When a detect step ran in the same invocation, and except
under Annotate, a required verifier follows (``verify-admitted-covered``: every admitted regex match the overlap
rule set aside lies under applied edits). Except under Annotate, a further verifier
(``verify-no-original``) reports the non-required check ``no_detected_value_added`` as an advisory, and another
(``verify-undetected-kept``) the advisory ``undetected_value_kept``. Substitute adds one more
(``verify-placeholder-in-text``), the advisory ``placeholder_in_text``, read from the placeholders its map step placed.
The legacy DataFrame projection derives from the
canonical result without rerunning work; Annotate output is an annotation result and is never Protected.

Substitute runs as one invocation. Its phase-scoped ``substitute-map`` step makes one ``LlmReplaceWorkflow`` call
over the whole frame (DataDesigner batches it); a row DataDesigner dropped gets no output and fails at that step.

- Record mode (no stable Session): the step reads each row's mentions, asks once per slot by alias
  (``generate_slot_assignments``), plans each mention's use (``occurrence_plan``) and emits the ``uses`` with their
  projection as the row's ``replacement_map``. A refused proposal gets a placeholder. ``replace`` applies the uses per
  mention, and ``verify-patches`` checks them with ``occurrence_plan.check`` and ``check_answers``.
- Stable Sessions first determine per-use coverage against the current guard. The map step requests
  only unresolved slots. Each target publishes the exact dependencies of its final edits.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from itertools import repeat
from types import MappingProxyType
from typing import Any

import pandas as pd

from anonymizer.config.replace_strategies import Annotate, LocalReplaceMethod, ReplaceMethod, Substitute
from anonymizer.engine.constants import COL_DETECTED_CLAIMS as COL_DETECTED_CLAIMS
from anonymizer.engine.constants import (
    COL_ENTITIES_BY_VALUE,
    COL_FINAL_ENTITIES,
    COL_PLACEHOLDER_IN_TEXT,
    COL_REPLACED_TEXT,
    COL_REPLACEMENT_APPLICATION,
    COL_REPLACEMENT_MAP,
    COL_REPLACEMENT_MAP_SOURCE,
    COL_TEXT,
    RECORD_ID_COLUMN,
    REGEX_SOURCE_KINDS,
)
from anonymizer.engine.detection.detect_step import (
    DetectionClaims,
    DetectionStage,
    NormalizedDetection,
    accepted_mentions,
    dropped_row_claims,
    missing,
    with_unlocated_advisory,
)
from anonymizer.engine.detection.result import DetectionFrame, _build_entities_by_value
from anonymizer.engine.edits import Edits
from anonymizer.engine.errors import AnonymizerWorkflowError, InvalidConfigError
from anonymizer.engine.graph_core.authoring import (
    Assessment,
    Assessor,
    Datum,
    GraphScope,
    Mention,
    Operation,
    ProtectionGraph,
    Requests,
    Workflow,
)
from anonymizer.engine.graph_core.execution import ProtectionResult, _Projection, frame_limits
from anonymizer.engine.graph_core.ports import DECISIONS, MENTIONS, SESSION, SOURCE, TARGET, TEXT, OperationIO
from anonymizer.engine.graph_core.public_kernel import register_kind
from anonymizer.engine.graph_core.session import BY_VALUE, Session, SessionView, Slot
from anonymizer.engine.graph_core.session import normalize as _fold
from anonymizer.engine.graph_core.stock import unbound
from anonymizer.engine.ndd.adapter import FailedRecord
from anonymizer.engine.ndd.backend import (
    register_plain_kind,
    run_invocation,
)
from anonymizer.engine.protection_policy import FailureStep, ReviewFlag, missed_repeat
from anonymizer.engine.replace.edit_evidence import EditEvidence, LeftoverChecks, OccurrenceEdit, assess_leftovers
from anonymizer.engine.replace.inserted_labels import LabelRule, label_rule
from anonymizer.engine.replace.llm_replace_workflow import (
    REDRAW_ATTEMPT,
    REPLACEMENT_MAP_SOURCE_LLM,
    SUBSTITUTE_COUNT_FIELDS,
    LlmReplaceWorkflow,
    _case_copies,
    _collision_safe_synthetic,
    _frame_claims,
    _identifier_values,
    _IdentifierRow,
    _requested_values,
    entity_pairs,
    placeholder_in_text,
)
from anonymizer.engine.replace.occurrence_plan import (
    Binding,
    OccurrencePlan,
    ProposalRequest,
    ServedSlots,
    SessionReads,
    Settlement,
    TextRule,
    Use,
    adjacent_refusals,
    bind,
    check,
    check_answers,
    first_label,
    identifier_hits,
    mention_text,
    missing_texts,
    own_text,
    plan_uses,
    slot_of,
    values_in,
)
from anonymizer.engine.replace.replace_runner import ReplacementResult, _drop_malformed_entities
from anonymizer.engine.replace.session_use import SessionPlan, freeze_uses
from anonymizer.engine.replace.strategies import _build_local_replacement_map
from anonymizer.engine.replace.substitute_text import _recase
from anonymizer.engine.row_partitioning import cell_text, resolve_source_positions
from anonymizer.engine.schemas import EntitiesByValueSchema, EntitiesSchema, EntitySchema
from anonymizer.engine.spans import Span, Spans
from anonymizer.engine.value_matching import (
    FoldedValues,
    MatchMode,
    TextOccurrences,
    count_values,
)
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
    "own_text": "protected",
    "missing_row": "protected",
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
    result = _protect_rows(graph, ReplacementRoute.stock(strategy), build_map, label_rule=label_rule(strategy))
    output_df[COL_REPLACEMENT_MAP] = [result.value(d, REPLACEMENT_MAP) for d in graph.targets]
    _log_stats(output_df[COL_REPLACEMENT_MAP])
    output_df[COL_REPLACED_TEXT] = [result.value(d) for d in graph.targets]
    output_df[COL_REPLACEMENT_APPLICATION] = [result.value(d, REPLACEMENT_APPLICATION) for d in graph.targets]
    tracker.log_final()
    return output_df


@dataclasses.dataclass(frozen=True)
class _Guard:
    """One host-side projection for the map phase and final checks. No other Record enters a request."""

    identifiers: FoldedValues
    absent: TextOccurrences | None = None
    revision: object = dataclasses.field(default_factory=object, init=False, repr=False)


_EMPTY_GUARD = _Guard(FoldedValues(()))


def _standalone_map_frame(dataframe: pd.DataFrame, graph: ProtectionGraph) -> pd.DataFrame:
    """Supply missing accepted pairs on the map copy only. Existing entries keep their order and
    values reported only in discarded or covered spans acquire no request authority.
    """
    views = list(dataframe.get(COL_ENTITIES_BY_VALUE, repeat(None, len(dataframe))))
    accepted: dict[Datum, list[Mention]] = {}
    for mention in graph.mentions:
        accepted.setdefault(mention.datum, []).append(mention)
    changed = COL_ENTITIES_BY_VALUE not in dataframe
    for i, owner in enumerate(graph.targets):
        if owner not in accepted:
            continue
        parsed = EntitiesByValueSchema.from_raw(views[i])
        existing = entity_pairs(parsed)
        additions: dict[str, list[str]] = {}
        for mention in accepted[owner]:
            pair = (mention_text(mention), mention.label)
            if pair not in existing:
                existing.add(pair)
                additions.setdefault(pair[0], []).append(pair[1])
        if additions:
            payload = parsed.model_dump()
            payload["entities_by_value"].extend({"value": v, "labels": labels} for v, labels in additions.items())
            views[i] = payload
            changed = True
    return dataframe.assign(**{COL_ENTITIES_BY_VALUE: views}) if changed else dataframe


def _pool_session(strategy: Substitute, session: Session | None) -> Session | None:
    """Direct engine callers can enter without the facade's Session admission."""
    if not strategy.fallback_pool:
        return session
    if session is None:
        return Session(stable_replacements=True)
    if not isinstance(session, Session) or not session.mode.stable_replacements:
        raise InvalidConfigError("A fallback pool requires a stable Session.")
    return session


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
    session = _pool_session(replace_method, session)
    failures: list[FailedRecord] = []
    placeholders: Counter[str] = Counter()
    at = list(range(len(dataframe))) if positions is None else list(positions)
    every = [True] * len(dataframe)
    graph = _lower(dataframe, COL_TEXT, COL_FINAL_ENTITIES)
    source = _standalone_map_frame(dataframe, graph)
    guard = _project_guard(dataframe, at, every, dropped, preview=map_arguments.get("preview_num_records"))
    call = _BoundCall(graph)
    if replace_method.fallback_pool:
        # Pre-detected rows can be dropped before lowering. Keep their text out of the pool too.
        call.dropped_sources = tuple(row.text for row in dropped)
    generate_uses = _slot_generator(
        llm_workflow,
        replace_method,
        map_arguments,
        failures,
        lambda target: (source, target, guard),
        placeholders,
        call=call,
    )
    result = _protect_rows(
        graph,
        "substitute",
        None,
        map_step=_slot_operation(generate_uses),
        session=session,
        bound=call,
        guard=lambda: guard,
        label_rule=label_rule(replace_method),
    )
    kept = [position for position, target in enumerate(graph.targets) if result.outcome(target).available]
    output_df = dataframe.iloc[kept].reset_index(drop=True)
    targets = [graph.targets[position] for position in kept]
    output_df[COL_REPLACEMENT_MAP] = [result.value(d, REPLACEMENT_MAP) for d in targets]
    output_df[COL_REPLACEMENT_MAP_SOURCE] = REPLACEMENT_MAP_SOURCE_LLM
    output_df[COL_REPLACED_TEXT] = [result.value(d) for d in targets]
    output_df[COL_REPLACEMENT_APPLICATION] = [result.value(d, REPLACEMENT_APPLICATION) for d in targets]
    labels = _shaping_labels(result, targets) if call.session else ()
    _flag_placeholders(output_df, labels)
    return ReplacementResult(
        output_df,
        failures,
        session_changes=result.session_changes,
        placeholder_counts=dict(placeholders),
        shaping_labels=labels,
    )


def _slot_uses(result: ProtectionResult, target: Datum) -> dict:
    uses = result.value(target, SLOT_USES)
    if uses is None:
        raise AnonymizerWorkflowError("Missing slot uses for a projected Substitute result")
    return uses


def _shaping_labels(result: ProtectionResult, targets: Sequence[Datum]) -> tuple[tuple[str, ...], ...]:
    """The shaping labels retained on each stable projection, without slot keys."""
    return tuple(tuple(_slot_uses(result, d).get("shaping_labels", ())) for d in targets)


def _flag_placeholders(output_df: pd.DataFrame, labels: tuple[tuple[str, ...], ...] = ()) -> None:
    """Set ``placeholder_in_text`` on every Substitute output row: whether its replaced text keeps a placeholder of its
    own map. It flags the row and the row stays met. Every Substitute route calls it once."""
    output_df[COL_PLACEHOLDER_IN_TEXT] = [
        placeholder_in_text(str(text), rmap, shaping_labels=labels[i] if labels else ())
        for i, (text, rmap) in enumerate(zip(output_df[COL_REPLACED_TEXT], output_df[COL_REPLACEMENT_MAP]))
    ]


@dataclasses.dataclass
class _BoundCall:
    """Host-side evidence shared by the map step, application and verifier for one invocation."""

    graph: ProtectionGraph
    collect_edits: bool = False
    bindings: dict[Mention, Binding] = dataclasses.field(default_factory=dict)
    resolver: Callable[[Mention, Binding], Binding] | None = None
    settlement: Settlement = dataclasses.field(default_factory=Settlement)

    session: SessionPlan | None = None
    dropped_sources: tuple[str, ...] = dataclasses.field(default=(), repr=False)
    edits: dict[Datum, EditEvidence] = dataclasses.field(default_factory=dict, repr=False)


def _slot_generator(
    llm_workflow: LlmReplaceWorkflow,
    replace_method: Substitute,
    map_arguments: dict[str, Any],
    failures: list[FailedRecord],
    frame: Callable[[tuple[Datum, ...]], tuple[pd.DataFrame, Sequence[Datum], _Guard]],
    placeholders: Counter[str],
    *,
    call: _BoundCall,
) -> Callable[..., Any]:
    """Bind the detected mentions to the graph before asking for any substitutes, then run
    ``plan_uses`` over answered targets in input order, under the call's
    identifiers and each Record's text rule. The same guard reaches final verification."""

    def generate_uses(
        target: tuple[Datum, ...], mentions: tuple[tuple[Mention, ...], ...], session: tuple[SessionView, ...]
    ) -> list[Any]:
        source, owners, guard = frame(target)
        by_datum = dict(zip(target, mentions))
        planned = [m for owner in owners for m in by_datum.get(owner, ())]
        view = session[0] if session and session[0].mode.stable_replacements else None
        bindings = bind(planned, call.graph.identities, "session" if view else "record", record_of=call.graph.record_of)
        if call.resolver is not None:
            bindings = {m: call.resolver(m, binding) for m, binding in bindings.items()}
        call.bindings = bindings
        # Canonical ownership and transport follow input order even for a reversed detector.
        rows = {owner: i for i, owner in enumerate(owners)}
        # Refuse unresolved targets before grouping, retaining all original claims in the guard.
        # Strict coverage scopes the refusal to a Record. Skip even its covered siblings, which
        # cannot release, so they never own a proposal needed by another Record.
        blocked = {}
        records = set()
        for mention, binding in bindings.items():
            if binding.status == "unresolved":
                blocked[mention.datum] = binding
                if binding.record is not None:
                    records.add(binding.record)
        for datum in call.graph.targets:
            if datum in blocked:
                cause = blocked[datum]
                step = (
                    FailureStep.IDENTITY_RESOLUTION if cause.record is not None else FailureStep.REPLACE_MAP_GENERATION
                )
                failures.append(FailedRecord(str(source[RECORD_ID_COLUMN].iloc[rows[datum]]), step, cause.reason))
        # Count each directly unresolved field once. Its covered siblings share the hold.
        for record in records:
            for member in record.members:
                rows.pop(member, None)
        owners = [d for d in call.graph.targets if d in rows and d not in blocked]
        source = source.iloc[[rows[d] for d in owners]]
        planned = [m for d in owners for m in by_datum.get(d, ())]
        by_value = _entities_by_value(source)
        if COL_FINAL_ENTITIES in source:
            for owner, entities, raw in zip(owners, by_value, source[COL_FINAL_ENTITIES]):
                copies = _case_copies(entities, raw)
                for m in by_datum.get(owner, ()):
                    if (mention_text(m), m.label) in copies:
                        bindings[m] = dataclasses.replace(bindings[m], case_copy=True)
        identifiers = guard.identifiers
        listed = {owner: _requested_values(cell) for owner, cell in zip(owners, by_value)}
        texts = {d: TextRule(own_text(d.text, by_datum[d]), guard.absent) for d in owners}
        occurrences = OccurrencePlan.prepare(owners, by_datum, bindings)
        if view is not None:
            pool = replace_method.fallback_pool
            call.session = SessionPlan(
                SessionReads(view),
                bindings,
                identifiers,
                texts,
                occurrences=occurrences,
                fallback_pool=pool,
                sources=tuple(d.text for d in call.graph.targets) + call.dropped_sources if pool else (),
            )
            call.session.prepare(owners, listed)
        requests = occurrences.requests(stable=call.session is not None)
        rows = {owner: i for i, owner in enumerate(owners)}
        dropped: set[Datum] = set()
        answered: list[tuple[ProposalRequest, dict[str, str]]] = []
        if requests:
            requested = [r.target for r in requests]
            result = llm_workflow.generate_slot_assignments(
                source.iloc[[rows[d] for d in requested]].copy(),
                targets=requested,
                mentions=planned,
                bindings=bindings,
                requests=requests,
                instructions=replace_method.instructions,
                **map_arguments,
            )
            failures.extend(result.failed_records)
            dropped = set(requested) - {requested[i] for i in result.source_positions}
            answered = sorted((*result.answered, *result.partial), key=lambda pair: rows[pair[0].target])
            for request, answers in answered:
                occurrences.receive(request, answers, result.retried)

        kept: list[Datum] = []
        for d in owners:
            if d in dropped:
                continue
            if occurrences.complete(d):
                kept.append(d)
                continue
            failures.append(
                FailedRecord(
                    str(source[RECORD_ID_COLUMN].iloc[rows[d]]),
                    FailureStep.REPLACE_MAP_GENERATION,
                    "A required shared slot was unanswered after generation",
                )
            )

        if call.session is not None:
            plan = call.session
            stable_outputs: dict[Datum, dict[str, Any]] = {}
            counts: Counter[str] = Counter()
            with stage_timer("LlmReplaceWorkflow.fold", consistency="session", input_row_count=len(owners)) as fields:
                for d, uses in plan.settle_all(kept, counts):
                    ordered = sorted(uses, key=lambda m: m.span.start)
                    stable_outputs[d] = _use_output(
                        ordered,
                        uses,
                        bindings,
                        tuple(dict.fromkeys(v for _, v, basis in uses.values() if basis == "placeholder")),
                    )
                    stable_outputs[d]["uses"].update(_receipt_starts(plan, ordered))
                    if any(plan.receipts[m].label != m.label for m in ordered):
                        # Keep the projection order for reporting, including homonyms.
                        shaped = {(mention_text(m), m.label, uses[m][1]): plan.receipts[m].label for m in ordered}
                        stable_outputs[d]["uses"]["shaping_labels"] = list(shaped.values())
                for reason, n in counts.items():
                    placeholders[_PLACEHOLDER_CAUSES[reason]] += n
                fields.update(dict.fromkeys(SUBSTITUTE_COUNT_FIELDS, 0))
                fields.update({key[-1]: n for key, n in plan.metrics.items()})
                fields["entry_count"] = sum(len(o["replacement_map"]["replacements"]) for o in stable_outputs.values())
                fields["records_with_placeholder"] = sum(bool(o["placeholders"]) for o in stable_outputs.values())
                fallbacks: dict[str, dict[str, int]] = {}
                for (label, reason), n in plan.fallbacks.items():
                    step = (
                        reason
                        if reason in ("own", "pool", "pool_fallback")
                        else "placeholder_" + _PLACEHOLDER_CAUSES[reason]
                    )
                    entry = fallbacks.setdefault(label, {})
                    entry[step] = entry.get(step, 0) + n
                fields["fallback_counts"] = fallbacks
            return [stable_outputs.get(d) for d in target]
        served = [occurrences.served(d) for d in kept]

        fold_seconds = 0.0

        def settle() -> _RecordFold:
            nonlocal fold_seconds
            started = time.perf_counter()
            call.settlement = Settlement()
            try:
                return _settle_records(kept, by_datum, bindings, served, identifiers, listed, texts, call.settlement)
            except BaseException:
                record_stage(
                    "LlmReplaceWorkflow.fold",
                    consistency="record",
                    elapsed_sec=fold_seconds + (time.perf_counter() - started),
                    status="error",
                    input_row_count=len(kept),
                )
                raise
            finally:
                fold_seconds += time.perf_counter() - started

        fold = settle()
        refused = fold.refused
        # Each Record's refused mentions and reasons, grouped once: the two passes below read one Record at a time.
        reasons_of: dict[Datum, list[tuple[Mention, str]]] = {}
        for m, reason in fold.unresolved.items():
            reasons_of.setdefault(m.datum, []).append((m, reason))
        counts = _refusal_counts(kept, served, refused, reasons_of, bindings, identifiers, texts)
        # Redraw the winning alias once even when only a later use refused it. Recheck every use below.
        redrawn = {datum: _redrawn_slots(refused[datum], reasons_of.get(datum, ()), bindings) for datum in kept}
        redraw_aliases: dict[Datum, set[str]] = {}
        for local_slots, _ in served:
            for slot, ms, _ in local_slots.entries.values():
                if slot in redrawn[local_slots.target]:
                    winner = call.settlement.answers[ms[0]]
                    redraw_aliases.setdefault(winner.target, set()).add(winner.alias)
        asked = [i for i, (owner, _) in enumerate(answered) if owner.target in redraw_aliases]
        if asked and hasattr(llm_workflow, "redraw_slots"):
            requests, forbidden = [], []
            for i in asked:
                request, ans = answered[i]
                aliases = [a for a in request.entries if a in redraw_aliases[request.target]]
                requests.append(request.subset(aliases, REDRAW_ATTEMPT))
                forbidden.append([ans[alias] for alias in aliases if alias in ans])
            redraw = llm_workflow.redraw_slots(
                source.iloc[[rows[answered[i][0].target] for i in asked]].copy(),
                requests=requests,
                forbidden=forbidden,
                model_configs=map_arguments["model_configs"],
                selected_models=map_arguments["selected_models"],
                instructions=replace_method.instructions,
                preview_num_records=map_arguments.get("preview_num_records"),
            )
            for retried, given, status in zip(requests, redraw.answers, redraw.status):
                counts["substitute_redraw_requests"] += status != "over_limit"
                counts["substitute_redraw_skipped_over_limit"] += status == "over_limit"
                counts["substitute_redraw_failed"] += status == "failed"
                occurrences.receive(retried, given)
            served = [occurrences.served(d) for d in kept]
            fold = settle()
        outputs, final, tally = fold.outputs, fold.refused, fold.tally
        counts["substitute_placeholders_after_redraw"] = sum(len(slots) for slots in final.values())
        if asked:
            counts["substitute_redraw_recovered"] = sum(len(redrawn[d] - final[d]) for d in kept)
        fallbacks: dict[str, dict[str, int]] = {}
        for (label, step), n in sorted(tally.items()):
            fallbacks.setdefault(label, {})[step] = n
            placeholders[step.removeprefix("placeholder_")] += n
        record_stage(
            "LlmReplaceWorkflow.fold",
            consistency="record",
            elapsed_sec=fold_seconds,
            status="completed",
            input_row_count=len(kept),
            entry_count=sum(len(o["replacement_map"]["replacements"]) for o in outputs.values() if isinstance(o, dict)),
            records_with_placeholder=sum(bool(slots) for slots in final.values()),
            fallback_counts=fallbacks,
            **counts,
        )
        return [outputs.get(datum) for datum in target]

    return generate_uses


def _slot_operation(generate_uses: Callable[..., Any]) -> Operation:
    return Operation.phase_scoped(
        "substitute-map",
        generate_uses,
        (TARGET, MENTIONS, SESSION),
        (REPLACEMENT_MAP, SLOT_USES, PLACEHOLDERS),
        Requests.opaque(),
    )


# Record-mode refusals a different answer could pass: these slots go to the redraw. ``held_elsewhere`` (the Session's
# assignment) and the binding reasons are not about the answer, and record mode makes neither.
_REDRAWN = frozenset(
    {"original_value", "foreign_identifier", "adjacent_identifier", "own_text", "missing_row", "substitute_taken"}
)


@dataclasses.dataclass
class _RecordFold:
    outputs: dict[Datum, dict[str, Any] | Exception] = dataclasses.field(default_factory=dict)
    refused: dict[Datum, set[Slot]] = dataclasses.field(default_factory=dict)
    tally: Counter[tuple[str, str]] = dataclasses.field(default_factory=Counter)
    unresolved: dict[Mention, str] = dataclasses.field(default_factory=dict)


def _settle_records(
    targets: Sequence[Datum],
    by_datum: Mapping[Datum, Sequence[Mention]],
    bindings: Mapping[Mention, Binding],
    served: Sequence[tuple[ServedSlots, Mapping[str, str]]],
    identifiers: FoldedValues,
    listed: Mapping[Datum, set[str]],
    texts: Mapping[Datum, TextRule],
    settlement: Settlement,
) -> _RecordFold:
    """Render each target once, retaining reservations only for its surviving proposals."""
    fold = _RecordFold()
    answers = dict(zip(targets, served, strict=True))

    def masked_slots(datum: Datum, uses: Mapping[Mention, Use], unresolved: Mapping[Mention, str]) -> set[Slot]:
        mentions = by_datum[datum]
        output = _record_outputs(
            mentions, bindings, uses, unresolved, answers[datum], fold.tally, identifiers, listed[datum]
        )
        fold.outputs[datum] = output
        fold.refused[datum] = _placeholder_slots(output, mentions, bindings)
        if isinstance(output, Exception):
            return {uses[m][0] for m in mentions if m in uses}
        return fold.refused[datum]

    _, fold.unresolved, _ = plan_uses(
        targets,
        (m for datum in targets for m in by_datum[datum]),
        bindings,
        served,
        call_identifiers=identifiers,
        listed=listed,
        texts=texts,
        settlement=settlement,
        masked_slots=masked_slots,
    )
    return fold


def _placeholder_slots(output: object, mentions: Sequence[Mention], bindings: Mapping[Mention, Binding]) -> set[Slot]:
    """The slots a Record's map-step output gives a placeholder (``_record_outputs``); none for a failed output."""
    if not isinstance(output, dict):
        return set()
    by_span = {(m.span.start, m.span.end): m for m in mentions}
    slots: set[Slot] = set()
    for use in output["uses"]["uses"]:
        if not isinstance(use, Mapping) or use.get("basis") != "placeholder":
            continue
        if type(use.get("start")) is not int or type(use.get("end")) is not int:
            continue
        m = by_span.get((use["start"], use["end"]))
        if m is not None and (slot := slot_of(m, bindings[m])) is not None:
            slots.add(slot)
    return slots


def _redrawn_slots(
    refused: set[Slot], reasons: Iterable[tuple[Mention, str]], bindings: Mapping[Mention, Binding]
) -> set[Slot]:
    """The refused slots of one Record that go to the redraw: each whose refusals (``reasons``, that Record's
    unresolved mentions) are all ones a different answer could pass (``_REDRAWN``). An adjacent-identifier refusal
    leaves no reason there."""
    kept_back = {slot_of(m, bindings[m]) for m, reason in reasons if reason not in _REDRAWN}
    return {slot for slot in refused if slot not in kept_back}


def _refusal_counts(
    kept: Sequence[Datum],
    answered: Sequence[tuple[ServedSlots, Mapping[str, str]]],
    refused: Mapping[Datum, set[Slot]],
    reasons_of: Mapping[Datum, Sequence[tuple[Mention, str]]],
    bindings: Mapping[Mention, Binding],
    identifiers: FoldedValues,
    texts: Mapping[Datum, TextRule],
) -> Counter[str]:
    """The count-only refusal fields of the fold stage, before any redraw: each refused slot once, by its first cause
    in the order claims (the call-identifier and adjacent-identifier rules), own_text, missing_row, else other; a slot
    with more than one of the first three causes also counts once as overlap. The redraw fields start at zero."""
    counts: Counter[str] = Counter({field: 0 for field in SUBSTITUTE_COUNT_FIELDS})
    for datum, (request, answers) in zip(kept, answered):
        slots = refused.get(datum, set())
        if not slots:
            continue
        reasons: dict[Slot, set[str]] = {}
        for m, reason in reasons_of.get(datum, ()):
            if (slot := slot_of(m, bindings[m])) is not None:
                reasons.setdefault(slot, set()).add(reason)
        rule = texts.get(datum, TextRule())
        for alias, (slot, _, _) in request.entries.items():
            if slot not in slots:
                continue
            candidate = answers.get(alias, "")
            why = reasons.get(slot, {"adjacent_identifier"})
            claims = bool(why & {"foreign_identifier", "adjacent_identifier"}) or identifiers.holds(candidate)
            own = rule.own is not None and rule.own.outside(candidate)
            missing = rule.missing is not None and rule.missing.outside(candidate)
            first = "claims" if claims else "own_text" if own else "missing_row" if missing else "other"
            counts[f"substitute_refusals_{first}"] += 1
            counts["substitute_refusals_overlap"] += claims + own + missing > 1
    return counts


def _record_outputs(
    mentions: Sequence[Mention],
    bindings: Mapping[Mention, Binding],
    uses: Mapping[Mention, Use],
    unresolved: Mapping[Mention, str],
    answered: tuple[ProposalRequest | ServedSlots, Mapping[str, str]],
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
    output = _use_output(
        ordered, record, bindings, tuple(dict.fromkeys(record[m][1] for m in ordered if record[m][2] == "placeholder"))
    )
    output["uses"].update(
        {
            "answers": [
                {"id": alias, "slot": slot[2], "shown": shown, "answer": answers[alias]}
                for alias, (slot, _, shown) in request.entries.items()
                if alias in answers
            ],
            "identifiers": _answer_identifiers(forms, identifiers),
            "listed": [form for form in forms if _fold(form) in listed_folds],
        }
    )
    return output


def _receipt_starts(plan: SessionPlan, ordered: Sequence[Mention]) -> dict[str, tuple[int, ...]]:
    """Publish local and composed provenance by occurrence, without exposing the Session slot."""
    starts = {
        "local_starts": tuple(m.span.start for m in ordered if plan.receipts[m].local),
        "composed_starts": tuple(m.span.start for m in ordered if plan.receipts[m].composed),
    }
    return {key: positions for key, positions in starts.items() if positions}


def _matches_scope(plan: SessionPlan, ordered: Sequence[Mention], uses: Mapping[str, Any]) -> bool:
    expected = _receipt_starts(plan, ordered)
    for key in ("local_starts", "composed_starts"):
        offsets = uses.get(key, ())
        if (
            not isinstance(offsets, (tuple, list))
            or any(type(offset) is not int for offset in offsets)
            or tuple(offsets) != expected.get(key, ())
        ):
            return False
    return True


def _use_output(
    ordered: Sequence[Mention],
    record: Mapping[Mention, Use],
    bindings: Mapping[Mention, Binding],
    placeholders: tuple[str, ...],
) -> dict[str, Any]:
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
            **({"case_copies": copies} if copies else {}),
        },
        "placeholders": placeholders,
    }


def _answer_forms(request: ProposalRequest | ServedSlots, answers: Mapping[str, str]) -> list[str]:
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
    mentions: Sequence[Mention],
    payload: object,
    bound: _BoundCall | None = None,
) -> tuple[dict[Mention, Use], dict[Slot, tuple[str, str]]]:
    """Place each use once against a source mention, independent of receipt order.

    Missing uses retain their per-label skipped counts. An invalid or duplicate
    receipt makes the plan ambiguous and cannot supply any Session decision.
    """
    raw = payload if isinstance(payload, Mapping) else {}
    by_span = {(m.span.start, m.span.end, m.label): m for m in mentions}
    uses: dict[Mention, Use] = {}
    bases = _RECORD_BASES
    if bound is not None and bound.session is not None:
        bases = bases.union(("by_value", "held", "fallback", "pool", "pool_fallback"))
    entries = raw.get("uses")
    if not isinstance(entries, (tuple, list)) or len(entries) > len(mentions):
        return {}, {}
    for u in entries:
        if (
            not isinstance(u, Mapping)
            or type(u.get("start")) is not int
            or type(u.get("end")) is not int
            or any(type(u.get(field)) is not str for field in ("label", "basis", "slot", "value"))
        ):
            return {}, {}
        m = by_span.get((u["start"], u["end"], u["label"]))
        if m is None or m in uses or u["basis"] not in bases:
            return {}, {}
        slot = (BY_VALUE, "", u["slot"]) if bound is None else slot_of(m, bound.bindings[m])
        if slot is None or slot[2] != u["slot"]:
            return {}, {}
        uses[m] = (slot, u["value"], u["basis"])
    if bound is not None:
        return uses, {
            use[0]: (answer.value, answer.shown)
            for m, use in uses.items()
            if (answer := bound.settlement.answers.get(m)) is not None
        }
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


def run_replace_pipeline(
    dataframe: pd.DataFrame,
    *,
    detect: Callable[[pd.DataFrame], DetectionFrame],
    replace_method: LocalReplaceMethod | Substitute,
    llm_workflow: LlmReplaceWorkflow | None,
    map_arguments: dict[str, Any],
    session: Session | None = None,
    binding_graph: ProtectionGraph | None = None,
    resolver: Callable[[Mention, Binding], Binding] | None = None,
) -> ReplacementResult:
    """Run ``detect``, the Substitute map step and the per-target replace and verify as one invocation.

    A row the detector drops fails at ``detect`` and blocks the later steps. Output rows are the detection frame's
    rows for the targets that reached the end; a row that fails at a step for any reason other than missing output
    (which that step's workflow already reports) is returned as a failed record naming the step and the reason.
    """
    if (
        binding_graph is not None
        and (binding_graph.identities or resolver is not None)
        and not isinstance(replace_method, Substitute)
    ):
        raise InvalidConfigError("Binding declarations require Substitute")
    malformed: list[FailedRecord] = []
    dropped: list[DroppedRow] = []
    placeholders: Counter[str] = Counter()
    guard = _EMPTY_GUARD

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

    stage = DetectionStage.bind(dataframe, detect_replaceable, binding_graph, repeats=missed_repeat("replace"))
    graph = stage.graph
    failures, elapsed = stage.state.failures, stage.state.elapsed
    call = _BoundCall(
        graph,
        resolver=resolver,
        collect_edits=bool(
            graph.identities
            or resolver
            or _Projection.collecting_for(graph, edits=True)
            or (binding_graph is not None and not isinstance(replace_method, Substitute))
        ),
    )

    def prepare_map(target: tuple[Datum, ...]) -> tuple[pd.DataFrame, list[Datum], _Guard]:
        nonlocal guard
        detection = stage.state.detection
        frame, owners = detection.frame.dataframe, detection.owners
        ready = _ready_mask(owners, target)
        guard = _project_guard(
            frame,
            detection.positions,
            ready,
            dropped,
            graph.targets,
            map_arguments.get("preview_num_records"),
            normalized=detection,
        )
        return frame.iloc[ready], [owner for owner, ok in zip(owners, ready) if ok], guard

    tracker = ProgressTracker(total=len(graph.targets), label="Replacement")
    generate_uses = unbound
    build_map = None
    if isinstance(replace_method, Substitute):
        session = _pool_session(replace_method, session)
        if llm_workflow is None:
            raise ValueError("Substitute requires an llm_workflow, but none was provided.")
        generate_uses = _slot_generator(
            llm_workflow,
            replace_method,
            map_arguments,
            failures,
            prepare_map,
            placeholders,
            call=call,
        )
    else:

        def build_map(position: int, entities: EntitiesSchema) -> dict[str, Any]:
            tracker.record_success()
            return _build_local_replacement_map(entities=entities, strategy=replace_method)

    route = ReplacementRoute.stock(replace_method, generate_uses)
    started = time.perf_counter()
    result = _protect_rows(
        graph,
        route,
        build_map,
        stage=stage,
        session=session,
        bound=call,
        guard=lambda: guard,
        label_rule=label_rule(replace_method),
    )
    replace_elapsed = time.perf_counter() - started - sum(elapsed)  # detection records its own stage
    failures.extend(malformed)
    detection = stage.state.detection
    targets = [d for d in graph.targets if result.outcome(d).available]
    available = set(targets)
    row_of = {datum: row for row, datum in enumerate(detection.owners)}
    frame = detection.frame.dataframe
    # A returned row with no output is a failed record; ``missing_output`` rows were reported by their own step.
    for a in result.attempts:
        if a.status == "failed" and a.reason != "missing_output" and a.target in row_of and a.target not in available:
            failures.append(FailedRecord(detection.rows[row_of[a.target]].record_id, a.operation, a.reason))
    output_df = frame.iloc[[row_of[d] for d in targets]].reset_index(drop=True)
    output_df[COL_REPLACEMENT_MAP] = [result.value(d, REPLACEMENT_MAP) for d in targets]
    if route.map_step is not None:
        output_df[COL_REPLACEMENT_MAP_SOURCE] = REPLACEMENT_MAP_SOURCE_LLM
    else:
        _log_stats(output_df[COL_REPLACEMENT_MAP])
    shown = output_df[COL_TEXT] if COL_TEXT in output_df.columns else repeat("", len(targets))
    # A row whose detected text is missing keeps the detection frame's own stringification (``<NA>`` for ``pd.NA``).
    output_df[COL_REPLACED_TEXT] = [str(text) if missing(text) else result.value(d) for d, text in zip(targets, shown)]
    output_df[COL_REPLACEMENT_APPLICATION] = [result.value(d, REPLACEMENT_APPLICATION) for d in targets]
    labels = _shaping_labels(result, targets) if call.session else ()
    if route.map_step is not None:  # only Substitute mints placeholders
        _flag_placeholders(output_df, labels)
    tracker.log_final()
    record_stage(
        "ReplacementWorkflow.run",
        elapsed_sec=replace_elapsed,
        strategy=type(replace_method).__name__,
        input_row_count=len(frame),
        output_row_count=len(output_df),
        failed_record_count=len(failures) - len(detection.frame.failed_records),
    )
    outcomes = tuple(with_unlocated_advisory(result.outcome(d), detection.rows[row_of[d]]) for d in targets)
    return ReplacementResult(
        dataframe=output_df,
        failed_records=failures,
        detection=detection.frame,
        detection_elapsed=elapsed[0],
        outcomes=outcomes,
        session_changes=result.session_changes,
        placeholder_counts=dict(placeholders),
        advisory_checks=declared_advisory_checks(result.prepared.workflow),
        shaping_labels=labels,
        occurrence_edits=tuple(tuple(call.edits[d].edits) for d in targets) if call.collect_edits else (),
    )


# A row dropped from the input before the detect step: its input position, its text and its claims (``dropped_row_claims``).
@dataclasses.dataclass(frozen=True)
class DroppedRow:
    position: int
    text: str
    claims: DetectionClaims
    malformed: bool


def dropped_rows(
    source: pd.DataFrame,
    returned: pd.DataFrame,
    positions: tuple[int, ...] | None,
    kept: Iterable[object],
    *,
    unsound: Iterable[object] = (),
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
    unsound_rows = set(unsound)
    source_text = source[COL_TEXT] if COL_TEXT in source else None
    return [
        DroppedRow(
            placed[row],
            cell_text(source_text.iloc[placed[row]]) if source_text is not None and placed[row] < len(source) else "",
            claims,
            row not in unsound_rows,
        )
        for row, claims in zip(gone, dropped_row_claims(returned.iloc[gone]), strict=True)
    ]


def _ready_mask(owners: Sequence[Datum], target: tuple[Datum, ...]) -> list[bool]:
    """Whether each of ``owners`` is in ``target``, with ``target``'s set built once: linear in the call's Records."""
    ready = set(target)
    return [owner in ready for owner in owners]


def _project_guard(
    frame: pd.DataFrame,
    positions: Sequence[int],
    ready: Sequence[bool],
    dropped: Sequence[DroppedRow],
    targets: Sequence[Datum] = (),
    preview: int | None = None,
    *,
    normalized: NormalizedDetection | None = None,
) -> _Guard:
    """Place all returned claims in source order, including withheld rows and salvaged drops.
    A missing due target or a malformed due row with no usable identifier contributes its input text.
    """
    if len(positions) != len(frame) or len(ready) != len(frame):
        raise AnonymizerWorkflowError("Substitute evidence does not align with its input positions")
    evidence: Iterable[_IdentifierRow]
    if normalized is None:
        views = frame.get(COL_ENTITIES_BY_VALUE, repeat(None, len(frame)))
        evidence = _frame_claims(frame, (view if ok else None for view, ok in zip(views, ready)))
    else:
        evidence = (
            _IdentifierRow(owner.text, (row.claims,), row.effective if ok else (), tuple(row.entities.entities))
            for owner, row, ok in zip(normalized.owners, normalized.rows, ready, strict=True)
        )
    rows: dict[int, _IdentifierRow | None] = dict.fromkeys(range(len(targets)))

    def place(pos: int, item: _IdentifierRow) -> None:
        if type(pos) is not int or pos < 0 or (targets and pos >= len(targets)) or rows.get(pos) is not None:
            raise AnonymizerWorkflowError("Invalid Substitute evidence position")
        rows[pos] = item

    for pos, item in zip(positions, evidence, strict=True):
        place(pos, item)
    absent = []
    # A returned malformed row with usable claims still restricts by those claims.
    for row in dropped:
        evidence_row = _IdentifierRow(row.text, (row.claims,))
        place(row.position, evidence_row)
        if row.malformed and (preview is None or row.position < preview) and not _identifier_values((evidence_row,)):
            absent.append(row.text)
    absent.extend(d.text for i, d in enumerate(targets[:preview]) if rows[i] is None)
    # An unanswered leaf still restricts its entire text. Its explicit identifiers may
    # also be substrings inside a longer token, beyond the whole-word missing-row check.
    if normalized is not None:
        for pos, contributions in normalized.frame.contributions.items():
            if rows[pos] is None:
                raw = {"entities": [span._to_entity() for span in contributions.declared]}
                place(pos, _IdentifierRow(targets[pos].text, (DetectionClaims.from_cells(raw, None),)))
    # Pre-detected frames have no target ledger. Their positions can include gaps after drops.
    order = rows if len(rows) == len(targets) else sorted(rows)
    identifiers = _identifier_values(row for i in order if (row := rows[i]) is not None)
    return _Guard(FoldedValues(identifiers), missing_texts(absent) if absent else None)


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


def _apply_uses(text: str, edits: Edits) -> str:
    if edits.source != text:
        raise ValueError("Edits belong to another source")
    return edits.apply()


def _version(value: object) -> object:
    """Snapshot only plain port values, preserving scalar types and order.

    Admission may convert a custom value to a different spelling, e.g. bytes to text.
    Leave that conversion to the graph and decode the normalized version independently.
    """
    try:
        return _snapshot(value)
    except RecursionError:
        # Never reuse a partial snapshot. The port still validates the original payload,
        # including cyclic or excessively nested custom metadata.
        return object()


def _snapshot(value: object) -> object:
    if type(value) is str:
        return value
    if type(value) is dict:
        return dict, tuple((_snapshot(k), _snapshot(v)) for k, v in value.items())
    if type(value) is list:
        return list, tuple(_snapshot(v) for v in value)
    if value is None or type(value) in (int, float, bool):
        return type(value), str(value)
    return object()


@dataclasses.dataclass(frozen=True, repr=False, eq=False)
class _Candidate:
    """Host-only evidence for one replacement operation. Graph ports copy the map and uses.

    Compare the copies by their plain contents, including scalar types (a numeric replacement can
    be significant). Only this operation creates a new candidate revision, even on equal text.
    """

    evidence: EditEvidence
    mentions: tuple[Mention, ...]
    version: object
    plan: Mapping[Mention, Use]
    answers: Mapping[Slot, tuple[str, str]]

    def matches(self, source: str, mentions: tuple[Mention, ...], payload: object) -> bool:
        return self.evidence.edits.source == source and self.mentions == mentions and self.version == _version(payload)


def _observed_labels(text: str, claims: DetectionClaims) -> dict[Span, list[str]]:
    """Additional labels require the exact same source interval. A nested claim keeps its own span."""
    labels: dict[Span, list[str]] = {}
    for entity in (*claims.spans, *claims.reconciled, *claims.discarded):
        span = Span.in_text(entity.start_position, entity.end_position, text)
        if span is not None and entity.label and text[span.slice] == entity.value:
            labels.setdefault(span, []).append(entity.label)
    return labels


def _slot_evidence(
    source: str,
    mentions: tuple[Mention, ...],
    uses: dict,
    plan: Mapping[Mention, Use],
    bound: _BoundCall | None,
    labels: Mapping[Span, Sequence[str]],
) -> EditEvidence:
    """Keep producer attribution off the public map, including when a different target supplied an answer."""
    sites = []
    for mention in mentions:
        use = plan.get(mention)
        winner = bound.settlement.answers.get(mention) if bound else None
        if bound and bound.session and (receipt := bound.session.receipts.get(mention)):
            winner = receipt.answer
        producer = (winner.request_id, winner.attempt, winner.alias) if winner else None
        sites.append(
            OccurrenceEdit(
                mention.span,
                mention.label,
                use[1] if use else None,
                use[2] if use else "missing",
                tuple(labels.get(mention.span, ())),
                producer,
            )
        )
    return EditEvidence.from_occurrences(source, sites, shaping_labels=uses.get("shaping_labels", ()))


def _protect_rows(
    graph: ProtectionGraph,
    name: str | ReplacementRoute,
    build_map: Callable[[int, EntitiesSchema], dict[str, Any]] | None,
    annotate: bool = False,
    map_step: Operation | None = None,
    stage: DetectionStage | None = None,
    session: Session | None = None,
    *,
    bound: _BoundCall | None = None,
    label_rule: LabelRule | None = None,
    guard: Callable[[], _Guard] = lambda: _EMPTY_GUARD,
) -> ProtectionResult:
    """Run ``replace`` then the patch verifier over every lowered row.

    ``replace`` applies the row's accepted ``mentions``. Each row's map comes from the map operation's
    ``replacement_map`` input when there is one, else from ``build_map`` over those mentions; ``stage``, when
    given, runs first and supplies the mentions the graph does not declare. The map phase seals one guard for the
    entire invocation. Verifiers read that same projection, even for a Record whose neighbour failed.
    ``session`` goes to ``prepare`` and ``protect``; under a stable one, a local ``build_map`` decides nothing, so
    ``replace`` returns no decisions.
    ``label_rule`` names the patches whose label spelling the added-value advisories skip (``label_spans``); without
    it nothing is skipped.
    """
    positions = {target: position for position, target in enumerate(graph.targets)}
    route = name if isinstance(name, ReplacementRoute) else ReplacementRoute(name, annotate, map_step)
    decisions = route.decisions(session)

    # TARGET identifies the candidate even when two rows have no mentions and equal source text.
    candidates: dict[Datum, _Candidate] = {}
    counts: dict[Datum, LeftoverChecks] = {}
    claims: dict[Datum, DetectionClaims] = {}

    def decode(
        source: str,
        target: Datum,
        mentions: tuple[Mention, ...],
        replacement_map: dict | None,
        uses: dict | None = None,
    ) -> _Candidate:
        if stage is not None and not claims:
            detection = stage.state.detection
            claims.update((d, row.claims) for d, row in zip(detection.owners, detection.rows))
        labels = _observed_labels(source, claims[target]) if target in claims else {}
        if uses is None:
            evidence = EditEvidence.from_map(
                source,
                ((m.span, m.label) for m in mentions),
                replacement_map,
                basis=route.name,
                observed_labels=labels,
                claimed_values={m.span: m.text or "" for m in mentions},
            )
            return _Candidate(evidence, mentions, _version(replacement_map), {}, {})
        plan, answers = _record_plan(mentions, uses, bound)
        evidence = _slot_evidence(source, mentions, uses, plan, bound, labels)
        return _Candidate(evidence, mentions, _version(uses), MappingProxyType(plan), MappingProxyType(answers))

    def current(
        source: str, target: Datum, mentions: tuple[Mention, ...], replacement_map: dict, uses: dict | None = None
    ) -> _Candidate:
        row = candidates[target]
        if not row.matches(source, mentions, replacement_map if uses is None else uses):
            # A changed payload must pass admission on its own. Do not let it inherit the candidate's counts.
            row = decode(source, target, mentions, replacement_map, uses)
            candidates[target] = row
        return row

    def replace(
        text: str,
        target: Datum,
        mentions: tuple[Mention, ...],
        replacement_map: dict[str, Any] | None = None,
        uses: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if route.map_step is None:
            assert build_map is not None, "a workflow without a map step needs build_map"
            entities = EntitiesSchema(
                entities=[
                    EntitySchema(
                        value=m.text or "", label=m.label, start_position=m.span.start, end_position=m.span.end
                    )
                    for m in mentions
                ]
            )
            replacement_map = build_map(positions[target], entities)
        row = candidates[target] = decode(text, target, mentions, replacement_map, uses)
        if bound is not None and bound.collect_edits:
            bound.edits[target] = row.evidence
        edits = row.evidence.edits
        out = {
            "text": _apply_uses(text, edits),
            "replacement_map": replacement_map,
            "application": row.evidence.application.to_metrics(),
        }
        if decisions and route.map_step is not None:
            assert bound is not None and bound.session is not None
            stable = bound.session
            exact = all(m in row.plan and stable.receipts[m].render(m, stable) == row.plan[m] for m in mentions)
            # Only the receipt of the actual candidate may authorize a Session update.
            exact = (
                exact
                and edits.apply() == out["text"]
                and uses is not None
                and _matches_scope(stable, sorted(mentions, key=lambda m: m.span.start), uses)
            )
            out["decisions"] = freeze_uses(stable, row.plan).decisions() if exact else ()
        elif decisions:
            out["decisions"] = ()
        return out

    def verify_patches(
        text: str,
        source: str,
        target: Datum,
        mentions: tuple[Mention, ...],
        replacement_map: dict,
        application: dict,
        assess: Assessor,
        uses: dict | None = None,
    ) -> Assessment:
        row = current(source, target, mentions, replacement_map, uses)
        projection = guard()
        if uses is None:
            return _verify_patches(
                text,
                source,
                mentions,
                replacement_map,
                application,
                assess,
                projection.identifiers,
                evidence=row.evidence,
            )
        return _verify_slot_uses(
            text,
            source,
            mentions,
            replacement_map,
            uses,
            application,
            assess,
            projection.identifiers,
            projection.absent,
            bound=bound,
            candidate=row,
        )

    def admitted_covered(
        text: str,
        source: str,
        target: Datum,
        mentions: tuple[Mention, ...],
        replacement_map: dict,
        assess: Assessor,
        uses: dict | None = None,
    ) -> Assessment:
        row = current(source, target, mentions, replacement_map, uses)
        return _verify_admitted_covered(text, source, claims.get(target), row.evidence, assess)

    def advisory(
        text: str,
        source: str,
        target: Datum,
        mentions: tuple[Mention, ...],
        replacement_map: dict,
        assess: Assessor,
        *,
        kept: bool,
        uses: dict | None = None,
    ) -> Assessment:
        try:
            row = current(source, target, mentions, replacement_map, uses)
            checks = counts[target] = assess_leftovers(
                row.evidence,
                text,
                label_rule,
                guard_revision=guard().revision,
                candidate_revision=row,
                previous=counts.get(target),
            )
            return assess(*(checks.kept if kept else checks.added))
        except Exception:
            return assess(None, "check_error")

    def placeholder_in_output(
        text: str,
        source: str,
        target: Datum,
        mentions: tuple[Mention, ...],
        replacement_map: dict,
        placeholders: object,
        assess: Assessor,
        uses: dict | None = None,
    ) -> Assessment:
        if not isinstance(placeholders, tuple):
            return assess(None, "no_placeholder_record")
        try:
            row = current(source, target, mentions, replacement_map, uses)
            return _verify_placeholder_in_text(row.evidence, placeholders, assess, by_uses=uses is not None)
        except Exception:
            return assess(None, "check_error")

    detect_op = stage.operation if stage else None
    workflow = route.workflow(
        detect_op,
        session,
        replace=replace,
        verify_patches=verify_patches,
        admitted_covered=admitted_covered,
        advisory=advisory,
        placeholder_in_output=placeholder_in_output,
    )
    workflow = _Projection.compose(graph, workflow)
    # The facade admits the workload it was given, as 0.4.0 did: its limits are sized to the input.
    limits = frame_limits(graph, workflow)
    on_empty = (detect_op,) if detect_op else ()
    # Bound and trace callers already own a projection. Flat Substitute can
    # settle protected uses immediately, under the graph execution lock.
    flat = decisions and route.map_step is not None and not _Projection.collecting_for(graph)
    with _Projection(graph, session, flat=True).collecting() if flat else contextlib.nullcontext():
        return run_invocation(graph, workflow, limits, session=session, on_empty=on_empty)


@dataclasses.dataclass(frozen=True)
class ReplacementRoute:
    """Bind the same operations and Session decision ports for inspection and execution."""

    name: str
    annotate: bool
    map_step: Operation | None

    @classmethod
    def stock(cls, strategy: ReplaceMethod, generate_uses: Callable[..., Any] = unbound) -> ReplacementRoute:
        step = _slot_operation(generate_uses) if isinstance(strategy, Substitute) else None
        return cls(type(strategy).__name__.lower(), isinstance(strategy, Annotate), step)

    @property
    def by_uses(self) -> bool:
        return self.map_step is not None and SLOT_USES in self.map_step.outputs

    def decisions(self, session: Session | None) -> bool:
        return session is not None and session.mode.stable_replacements and (self.map_step is None or self.by_uses)

    def workflow(
        self,
        detect_op: Operation | None,
        session: Session | None,
        *,
        replace: Callable[..., Any] = unbound,
        verify_patches: Callable[..., Any] = unbound,
        admitted_covered: Callable[..., Any] = unbound,
        advisory: Callable[..., Any] = unbound,
        placeholder_in_output: Callable[..., Any] = unbound,
    ) -> Workflow:
        map_step = self.map_step
        decisions = (DECISIONS,) if self.decisions(session) else ()
        mapped = (REPLACEMENT_MAP,) if map_step is not None else ()
        uses = (SLOT_USES,) if self.by_uses else ()
        replace_outputs = (TEXT, REPLACEMENT_MAP, REPLACEMENT_APPLICATION, *decisions)
        replace_inputs = (TEXT, TARGET, MENTIONS, *mapped, *uses)
        evidence = (TEXT, SOURCE, MENTIONS, REPLACEMENT_MAP)
        advisory_inputs = (*evidence, *uses, TARGET)
        operations = (
            Operation("replace", replace, replace_inputs, replace_outputs),
            Operation.verifier(
                "verify-patches",
                verify_patches,
                (*evidence, REPLACEMENT_APPLICATION, *uses, TARGET),
                checks=("replacements_applied",),
                subject=(TEXT,),
            ),
        )
        requires: tuple[str, ...] = ("replacements_applied",)
        # Only a detect step in this invocation carries the matches its overlap rule set aside. Annotate
        # keeps each original inside its label by design, so it has no protective edit to require.
        if detect_op is not None and not self.annotate:
            operations += (
                Operation.verifier(
                    "verify-admitted-covered",
                    admitted_covered,
                    (*evidence, *uses, TARGET),
                    checks=(ADMITTED_MATCHES_COVERED,),
                    subject=(TEXT,),
                ),
            )
            requires += (ADMITTED_MATCHES_COVERED,)
        if not self.annotate:  # Annotate keeps each original inside its label by design
            for name, kept, check in (
                ("verify-no-original", False, "no_detected_value_added"),
                ("verify-undetected-kept", True, ReviewFlag.UNDETECTED_VALUE_KEPT.value),
            ):
                operations += (
                    Operation.verifier(
                        name, partial(advisory, kept=kept), advisory_inputs, checks=(check,), subject=(TEXT,)
                    ),
                )
        if map_step is not None:  # only Substitute mints placeholders
            placeholder = Operation.verifier(
                "verify-placeholder-in-text",
                placeholder_in_output,
                (*advisory_inputs, PLACEHOLDERS),
                checks=(ReviewFlag.PLACEHOLDER_IN_TEXT.value,),
                subject=(TEXT,),
            )
            operations = (*operations, placeholder)
        operations = (*(s for s in (detect_op, map_step) if s is not None), *operations)
        release = "annotation" if self.annotate else "protected"
        return Workflow(self.name, operations, release=release, requires=requires)


def _verify_patches(
    text: str,
    source: str,
    mentions: tuple[Mention, ...],
    replacement_map: dict,
    application: dict,
    assess: Assessor,
    inventory: FoldedValues = _EMPTY_GUARD.identifiers,
    *,
    evidence: EditEvidence | None = None,
) -> Assessment:
    """Reconstruct source-plus-patches, one patch per accepted mention, and compare with the candidate. With
    ``inventory`` (a Substitute call's identifier set, held in the host), the candidate must not spell one of its
    values across a placed edit (``identifier_in_output``)."""
    if evidence is None:
        evidence = EditEvidence.from_map(source, ((m.span, m.label) for m in mentions), replacement_map)
    edits = evidence.exact
    if len(edits) != len(mentions):
        return assess(False, "unpatched_mention")
    satisfied = (
        edits.apply() == text and len(evidence.edits) == len(mentions) and application.get("skipped_span_count") == 0
    )
    if satisfied and _spells_identifier(source, mentions, edits, text, inventory):
        return assess(False, "identifier_in_output")
    return assess(satisfied, "" if satisfied else "reconstruction_mismatch")


ADMITTED_MATCHES_COVERED = "admitted_matches_covered"


def _verify_admitted_covered(
    text: str, source: str, claims: DetectionClaims | None, evidence: EditEvidence, assess: Assessor
) -> Assessment:
    """Every admitted regex match the overlap rule set aside must lie under edits this candidate applied.

    Reconciliation keeps one of two crossing matches and replaces only that one, so the other's remaining
    characters would be released as they are. The matches set aside are read from the detection's own claims,
    with their offsets: nothing is detected again and no text is searched. The edits are the candidate's exact
    ones, they must rebuild ``text``, and one that leaves its span unchanged protects nothing. Adjacent edits
    count together, so a match bridged by two kept neighbours passes and a one-character gap fails
    (``uncovered_admitted_match``). The kept mentions, their labels and their identities are untouched.

    Detection coverage says whether the detector answered and is not changed here. Claims without candidate
    lineage (a caller's detector, whose crossing spans already fail at ``detect``, or an older claims cell)
    name no match to check, and neither do matches from a model or the augmenter: those pass unexamined.
    """
    owed = [
        candidate.span
        for candidate in (claims.discarded if claims is not None else ())
        if any(origin.source_kind in REGEX_SOURCE_KINDS for origin in candidate.accepted_origins)
    ]
    if not owed:
        return assess(True)
    edits = evidence.exact
    if edits.apply() != text:
        return assess(False, "reconstruction_mismatch")
    protected = Spans(edit.span for edit in edits if edit.replacement != source[edit.span.slice]).merged()
    covered = all(protected.container_of(span) is not None for span in owed)
    return assess(covered, "" if covered else "uncovered_admitted_match")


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
    missing: TextOccurrences | None = None,
    *,
    bound: _BoundCall | None = None,
    candidate: _Candidate | None = None,
) -> Assessment:
    """Record-mode Substitute's ``replacements_applied``, the sibling of ``_verify_patches``: every mention has a
    use (``unpatched_mention``), the uses pass ``occurrence_plan.check`` (coverage, slots, refusals, reconstruction)
    and ``check_answers`` (each proposal is its slot's answer; each placeholder replaces a refused answer and
    carries the slot's first label), both under the call identifiers. The replacement map must match their
    projection (``projection_mismatch``). ``inventory`` is the call's identifier
    set, handed over in the host and never part of a row's outputs: ``check`` reads it as its identifiers, so final
    text that spells one across a placed edit is ``identifier_in_output`` whether or not the map step saw it, and
    ``check_answers`` re-renders the answers under it and must find the same slots refused. When no editable slot is
    left under such a match, the finding stands and the row fails ``replacements_applied``. The reason names the
    first finding, never record text."""
    if candidate is None:
        plan, answers = _record_plan(mentions, uses, bound)
        evidence = _slot_evidence(source, mentions, uses, plan, bound, {})
    else:
        plan, answers, evidence = candidate.plan, candidate.answers, candidate.evidence
    if len(plan) != len(mentions) or (not mentions and uses.get("uses") not in ([], ())):
        return assess(False, "unpatched_mention")
    ordered = sorted(mentions, key=lambda m: m.span.start)
    if bound is None:
        copies = set(uses.get("case_copies", ()))
        bindings = {m: Binding("unbound", scope="record", case_copy=m.span.start in copies) for m in ordered}
    else:
        bindings = bound.bindings
    edits = dict(zip(ordered, evidence.edits, strict=True))
    # A standalone verifier can only reconstruct the answer-local restrictions in the payload.
    # The route always supplies the original index, even when empty.
    identifiers = _record_identifiers(uses) if inventory is None else inventory
    listed = _record_listed(uses)
    if inventory is None:
        inventory = _EMPTY_GUARD.identifiers
    near = values_in(inventory, text)
    texts = TextRule(own_text(source, ordered), missing)
    stable = bound.session if bound is not None else None
    if stable and ordered:
        listed = list(stable.originals[ordered[0].datum])
        references: dict[Slot, tuple[str, str]] = {}
        for m, (slot, _, _) in plan.items():
            if (receipt := stable.receipts.get(m)) and receipt.pool:
                references[slot] = (receipt.value, receipt.shown)
            elif winner := stable.answers.get(slot):
                references[slot] = (winner.value, winner.shown)
        answers = references
    findings = check(
        source,
        ordered,
        bindings,
        plan,
        edits,
        text,
        near,
        view=stable.reads if stable else None,
        references=answers if bound is not None else None,
        call_identifiers=identifiers,
        listed=listed,
        texts=texts,
    )
    if stable:
        for m in ordered:
            receipt = stable.receipts.get(m)
            if receipt is None or plan[m] != receipt.render(m, stable):
                findings.append(("answer_mismatch", m))
            elif receipt.pool and not stable.valid_pool(receipt, m):
                findings.append(("pool_mismatch", m))
        if not findings and not _matches_scope(stable, ordered, uses):
            findings.append(("receipt_mismatch", None))
    else:
        findings += check_answers(
            ordered,
            bindings,
            plan,
            answers,
            call_identifiers=identifiers,
            listed=listed,
            identifiers=inventory,
            texts=texts,
            reserved=bound.settlement.taken if bound is not None else (),
        )
    if replacement_map != _projection(ordered, plan):
        findings.append(("projection_mismatch", None))
    if application.get("skipped_span_count") != 0:
        findings.append(("reconstruction_mismatch", None))
    return assess(not findings, findings[0][0] if findings else "")


def _verify_placeholder_in_text(
    evidence: EditEvidence, placeholders: tuple[str, ...], assess: Assessor, *, by_uses: bool
) -> Assessment:
    """Count each occurrence of a placeholder minted and applied on this row.

    Neither a literal placeholder in the input nor a proposal that happens to look like one
    counts. A held mask is also distinct from a placeholder minted during this call.
    """
    placed = set(placeholders)
    if by_uses:
        count = sum(item.basis == "placeholder" and item.patch in placed for item in evidence.occurrences)
    else:
        count = sum(edit.replacement in placed for edit in evidence.exact)
    return assess(not count, f"placeholders:{count}" if count else "")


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
