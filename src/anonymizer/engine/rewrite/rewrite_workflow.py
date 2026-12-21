# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from numbers import Real
from typing import Any

import pandas as pd
import pyarrow as pa
from data_designer.config.models import ModelConfig

from anonymizer.config.models import EvaluateModelSelection, ReplaceModelSelection, RewriteModelSelection
from anonymizer.config.rewrite import EvaluationCriteria, PrivacyGoal
from anonymizer.engine.constants import (
    COL_ANY_HIGH_LEAKED,
    COL_AUGMENTED_ENTITIES,
    COL_DETECTION_INVALID_ENTITIES,
    COL_DETECTION_VALID,
    COL_ENTITIES_BY_VALUE,
    COL_FINAL_ENTITIES,
    COL_JUDGE_EVALUATION,
    COL_LATENT_ENTITIES,
    COL_LEAKAGE_MASS,
    COL_NEEDS_HUMAN_REVIEW,
    COL_NEEDS_REPAIR,
    COL_PRIVACY_ITEMS_OMITTED,
    COL_PRIVACY_QA_REANSWER,
    COL_QUALITY_QA_COMPARE,
    COL_QUALITY_QA_REANSWER,
    COL_REPAIR_ITERATIONS,
    COL_REPLACEMENT_MAP,
    COL_REWRITTEN_TEXT,
    COL_REWRITTEN_TEXT_NEXT,
    COL_SENSITIVITY_DISPOSITION,
    COL_TEXT,
    COL_UTILITY_SCORE,
    COL_WEIGHTED_LEAKAGE_RATE,
)
from anonymizer.engine.detection.detect_step import (
    DetectState,
    NormalizedDetection,
    UnlocatedCount,
    detect_step,
    with_unlocated_advisory,
)
from anonymizer.engine.detection.result import DetectionFrame
from anonymizer.engine.evaluation.detection_judge import DetectionJudgeWorkflow
from anonymizer.engine.graph_core.authoring import (
    ASSESSOR,
    DATUM,
    TEXT,
    Assessment,
    Assessor,
    Datum,
    Limits,
    Operation,
    ProtectionGraph,
    Requests,
    Workflow,
)
from anonymizer.engine.graph_core.execution import ProtectionResult, TargetOutcome
from anonymizer.engine.graph_core.public_kernel import register_kind
from anonymizer.engine.graph_core.stages import run_stages
from anonymizer.engine.ndd.adapter import FailedRecord, NddAdapter
from anonymizer.engine.ndd.backend import (
    call_on_empty_input,
    raise_if_cancelled,
    rows_as_graph,
    run_invocation,
)
from anonymizer.engine.ndd.model_response import no_response
from anonymizer.engine.ndd.workflow_utils import run_columns
from anonymizer.engine.protection_policy import FailureReason, FailureStep, ReviewFlag, missed_repeat
from anonymizer.engine.replace.llm_replace_workflow import LlmReplaceWorkflow, placeholder_in_text
from anonymizer.engine.rewrite.domain_classification import DomainClassificationWorkflow
from anonymizer.engine.rewrite.entity_classification import EntityClassificationWorkflow
from anonymizer.engine.rewrite.evaluate import EvaluateWorkflow
from anonymizer.engine.rewrite.final_judge import FinalJudgeWorkflow
from anonymizer.engine.rewrite.parsers import normalize_payload, parse_sensitivity_disposition
from anonymizer.engine.rewrite.qa_generation import QAGenerationWorkflow
from anonymizer.engine.rewrite.repair import RepairWorkflow
from anonymizer.engine.rewrite.response_summary import mark_evaluation_unavailable, warn_kept_without_response
from anonymizer.engine.rewrite.rewrite_generation import (
    RewriteGenerationWorkflow,
)
from anonymizer.engine.rewrite.sensitivity_disposition import SensitivityDispositionWorkflow
from anonymizer.engine.row_partitioning import (
    ROW_ORDER_COL,
    merge_and_reorder,
    resolve_source_positions,
    restore_diagnostic_columns,
    source_positions,
    split_rows,
)
from anonymizer.engine.schemas import EntitiesByValueSchema, EntitiesSchema
from anonymizer.engine.spans import Spans
from anonymizer.engine.value_matching import Leftover, MatchMode, count_values, entity_spans, format_cause
from anonymizer.measurement import record_stage, stage_timer

logger = logging.getLogger("anonymizer.rewrite.workflow")

REWRITE_METRICS = register_kind("rewrite-metrics", lambda v: isinstance(v, dict), copy=dict)

_PASSTHROUGH_DEFAULTS: dict[str, object] = {
    COL_UTILITY_SCORE: 1.0,
    COL_LEAKAGE_MASS: 0.0,
    COL_WEIGHTED_LEAKAGE_RATE: 0.0,
    COL_ANY_HIGH_LEAKED: False,
    COL_NEEDS_HUMAN_REVIEW: False,
    COL_REPAIR_ITERATIONS: 0,
}

_EVALUATION_PAYLOAD_COLUMNS = (
    COL_QUALITY_QA_REANSWER,
    COL_PRIVACY_QA_REANSWER,
    COL_QUALITY_QA_COMPARE,
)


def _detection_valid_fraction(row: pd.Series) -> float | None:
    """Convert bool COL_DETECTION_VALID to a 0–1 fraction for rewrite evaluate output.

    The detection judge stores a bool (all_valid) but rewrite evaluate surfaces
    a fraction so it sits on the same scale as utility_score and leakage_mass.
    Returns None when the score cannot be computed (judge unavailable or entity
    parsing failed).
    """
    valid = row.get(COL_DETECTION_VALID)
    if valid is None:
        return None
    if bool(valid):
        return 1.0
    invalid = row.get(COL_DETECTION_INVALID_ENTITIES)
    invalid_count = len(invalid) if isinstance(invalid, list) else 0
    try:
        total = sum(
            len(e.labels) for e in EntitiesByValueSchema.from_raw(row.get(COL_ENTITIES_BY_VALUE)).entities_by_value
        )
    except Exception:
        logger.warning(
            "Could not parse entities_by_value to compute detection_valid fraction; defaulting to None.",
        )
        return None
    if total == 0 or invalid_count == 0:
        # Reachable only when valid is False (True returns early above).
        # total == 0: judge flagged invalid detections but no entities were found — score is uncomputable.
        # invalid_count == 0: judge flagged the row invalid but listed no specific invalid
        # entities — would spuriously produce 1.0 without this guard.
        return None
    return max(0.0, (total - invalid_count) / total)


def _has_entities(entities_by_value: object) -> bool:
    """Return True if this record has at least one detected entity."""
    entities_by_value = normalize_payload(entities_by_value)
    if entities_by_value is pd.NA or not entities_by_value or not isinstance(entities_by_value, dict):
        return False
    items = entities_by_value.get("entities_by_value")
    if not isinstance(items, list):
        return False
    return len(items) > 0


def _has_latent_entities(latent: object) -> bool:
    """Return True if this record has at least one latent entity; a missing or malformed cell has none."""
    latent = normalize_payload(latent)
    if not isinstance(latent, dict):
        return False
    items = latent.get("latent_entities")
    return isinstance(items, list) and len(items) > 0


def routes_to_rewrite(entities_by_value: object, latent: object = None) -> bool:
    """Whether a Rewrite row takes the model route: it has an explicit or a latent entity.

    Only a row with neither passes through unchanged. A latent entity defers to the privacy goal: the disposition
    decides whether it is protected, as it does for latent entries on a row with explicit entities.
    """
    return _has_entities(entities_by_value) or _has_latent_entities(latent)


_ROUTE_COL = "_anonymizer_routes_to_rewrite"


def _split_detection(normalized: NormalizedDetection, keep: set[Datum]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The (model-route, passthrough) rows of ``normalized`` whose owner is in ``keep``.

    The route still reads the frame's cells (``routes_to_rewrite``), not the normalized rows: a row with no spans
    keeps the detector's own view, which can list pairs its ``extra_values`` do not, so routing on the normalization
    would move rows."""
    halves = _split_rewrite_rows(normalized.frame.dataframe)
    owned = [f[f[ROW_ORDER_COL].map(lambda o: normalized.owners[o] in keep).astype(bool)] for f in halves]
    return owned[0], owned[1]


def _split_rewrite_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``df`` into (model-route, passthrough) rows by ``routes_to_rewrite``, with row-order tracking."""
    latent = df[COL_LATENT_ENTITIES] if COL_LATENT_ENTITIES in df.columns else [None] * len(df)
    marked = df.assign(**{_ROUTE_COL: [routes_to_rewrite(e, la) for e, la in zip(df[COL_ENTITIES_BY_VALUE], latent)]})
    routed, passthrough = split_rows(marked, column=_ROUTE_COL, predicate=bool)
    return routed.drop(columns=_ROUTE_COL), passthrough.drop(columns=_ROUTE_COL)


def _normalize_evaluation_payloads(df: pd.DataFrame) -> None:
    for column in _EVALUATION_PAYLOAD_COLUMNS:
        if column in df.columns:
            df[column] = df[column].map(normalize_payload)


def _join_new_columns(
    target: pd.DataFrame,
    source: pd.DataFrame,
    *,
    source_positions: tuple[int, ...] | None = None,
    overwrite: bool = False,
    seed_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Copy columns from source into target by the adapter's declared correspondence.

    ``source_positions`` (else unique record IDs, see ``resolve_source_positions``) names the
    target row of each source row; target rows the adapter dropped (tracked via
    ``failed_records``) are removed and source is reordered to match the surviving target rows.

    Set ``overwrite=True`` to update existing columns that the workflow
    produced (e.g. re-evaluate after repair). Seed columns passed through
    the adapter are excluded from overwrite to prevent re-serialization artifacts.
    """
    positions = resolve_source_positions(target, source, source_positions)
    if len(source) != len(target):
        logger.warning(
            "Row count mismatch: target=%d, source=%d; dropping %d failed row(s).",
            len(target),
            len(source),
            len(target) - len(source),
        )
    if positions != tuple(range(len(target))):
        order = sorted(range(len(positions)), key=positions.__getitem__)
        target = target.iloc[[positions[i] for i in order]].reset_index(drop=True)
        source = source.iloc[order].reset_index(drop=True)

    skip = set(seed_cols) if seed_cols else set()
    for col in source.columns:
        if col in skip:
            continue
        if col not in target.columns or overwrite:
            target[col] = source[col].values
    return target


def _join_preserving(
    target: pd.DataFrame,
    source: pd.DataFrame,
    defaults: dict[str, object],
    *,
    source_positions: tuple[int, ...] | None = None,
) -> pd.DataFrame:
    """Keep complete-stage trace columns; default diagnostics after row drops."""
    if len(source) == len(target):
        defaults = dict.fromkeys(column for column in source if column not in target)
    return restore_diagnostic_columns(target, source, defaults, source_positions=source_positions)


def _apply_passthrough_defaults(
    df: pd.DataFrame,
    *,
    text_col: str = COL_TEXT,
    defaults: dict[str, object] | None = None,
) -> pd.DataFrame:
    """Set default output columns on passthrough (no-entity) rows. A row whose augmenter proposed a value not found in
    the text (``UnlocatedCount``) needs human review: its only proposals may all have been unlocated."""
    df[COL_REWRITTEN_TEXT] = df[text_col]
    for col, default in (defaults or _PASSTHROUGH_DEFAULTS).items():
        df[col] = default
    if COL_NEEDS_HUMAN_REVIEW in df.columns and COL_AUGMENTED_ENTITIES in df.columns:
        unlocated = df[COL_AUGMENTED_ENTITIES].map(_has_unlocated).astype(bool)
        df[COL_NEEDS_HUMAN_REVIEW] = df[COL_NEEDS_HUMAN_REVIEW].astype(bool) | unlocated
    return df


def _has_unlocated(cell: object) -> bool:
    """Whether an ``_augmented_entities`` cell holds an augmenter value that could not be found in the text."""
    return UnlocatedCount.of(cell) is not None


def flag_unlocated(frame: pd.DataFrame, detected: pd.DataFrame) -> pd.DataFrame:
    """``frame`` with ``needs_human_review`` set on each row whose record has an ``UnlocatedCount`` in ``detected``.

    Rows are matched by record id (``source_positions``), so a runner may drop or reorder rows. Only flagged rows
    change; the column is added (``False`` elsewhere) only when some row is flagged. The built-in runner already sets
    the flag, so applying this to its output changes nothing; it covers a custom runner that does not forward to it."""
    if COL_AUGMENTED_ENTITIES not in detected.columns:
        return frame
    cells = detected[COL_AUGMENTED_ENTITIES].tolist()
    flagged = pd.Series(
        [p is not None and _has_unlocated(cells[p]) for p in source_positions(detected, frame)],
        index=frame.index,
        dtype=bool,
    )
    if not flagged.any():
        return frame
    current = frame[COL_NEEDS_HUMAN_REVIEW] if COL_NEEDS_HUMAN_REVIEW in frame.columns else False
    return frame.assign(**{COL_NEEDS_HUMAN_REVIEW: pd.Series(current, index=frame.index).mask(flagged, True)})


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RewriteResult:
    dataframe: pd.DataFrame
    failed_records: list[FailedRecord]
    source_positions: tuple[int, ...] | None = None
    detection: DetectionFrame | None = None  # set when detection ran in the same invocation
    detection_elapsed: float = 0.0
    outcomes: tuple[TargetOutcome, ...] | None = None  # one per output row, when the rows ran as one invocation


# ---------------------------------------------------------------------------
# Kernel sequence
# ---------------------------------------------------------------------------


@dataclass
class _Rows:
    """The rows a sequence of stages works on, and the failures they have reported."""

    frame: pd.DataFrame
    failed: list[FailedRecord] = field(default_factory=list)
    passing: pd.DataFrame = field(default_factory=pd.DataFrame)
    failing: pd.DataFrame = field(default_factory=pd.DataFrame)
    converged: bool = False


def _withhold_rewritten_text(df: pd.DataFrame) -> None:
    """Null the rewritten text of rows whose replacements could not be applied.

    When every rewrite in a DataDesigner batch is withheld, the rewritten column arrives as ``null[pyarrow]``
    and a masked assignment into it aborts the process inside pyarrow. That column holds only nulls, so give it
    the Arrow string dtype a partially withheld batch has: that of the batch's source text.
    """
    column = df[COL_REWRITTEN_TEXT]
    if isinstance(column.dtype, pd.ArrowDtype) and pa.types.is_null(column.dtype.pyarrow_dtype):
        text = df[COL_TEXT].dtype if COL_TEXT in df.columns else None
        dtype = (
            text
            if isinstance(text, pd.ArrowDtype)
            and (pa.types.is_string(text.pyarrow_dtype) or pa.types.is_large_string(text.pyarrow_dtype))
            else pd.ArrowDtype(pa.string())
        )
        df[COL_REWRITTEN_TEXT] = pd.Series(pd.array([None] * len(df), dtype=dtype), index=df.index)
        return


class RewriteUnavailable(Exception):
    """A row's extracted rewrite is not text. ``reason`` names the step whose response was unavailable; the row's
    outcome carries it in place of the kernel's ``raised``."""

    def __init__(self, message: str, reason: FailureReason = FailureReason.RAISED) -> None:
        super().__init__(message)
        self.reason = reason


def _unavailable_step(row: dict[str, object]) -> FailureReason:
    """The step that left ``row`` without text: the disposition (no disposition payload, whether ``None`` or the
    frame's NaN), the repair (after a round), or the first rewrite."""
    if not isinstance(row.get(COL_SENSITIVITY_DISPOSITION), Mapping):
        return FailureReason.DISPOSITION_UNAVAILABLE
    iterations = row.get(COL_REPAIR_ITERATIONS)
    if isinstance(iterations, Real) and float(iterations) > 0:  # NaN compares False: no round ran
        return FailureReason.REPAIR_UNAVAILABLE
    return FailureReason.REWRITE_UNAVAILABLE


def _rewrite_entry(row: dict[str, object]) -> dict[str, object] | RewriteUnavailable:
    """One target's ``rewrite`` output: its text and the metrics the final checks read."""
    text = row[COL_REWRITTEN_TEXT]
    if not isinstance(text, str):
        return RewriteUnavailable("the rewritten text is not a string", _unavailable_step(row))
    metrics = {
        "utility_score": row.get(COL_UTILITY_SCORE),
        "leakage_mass": row.get(COL_LEAKAGE_MASS),
        "any_high_leaked": row.get(COL_ANY_HIGH_LEAKED),
        "weighted_leakage_rate": row.get(COL_WEIGHTED_LEAKAGE_RATE),
        **_leftover_metrics(row),
        "placeholder_in_text": placeholder_in_text(text, row.get(COL_REPLACEMENT_MAP)),
        # The final evaluation left a privacy question unanswered; False when it was not asked (passthrough rows).
        "privacy_items_omitted": _set(row.get(COL_PRIVACY_ITEMS_OMITTED)),
        ReviewFlag.AUGMENTER_UNLOCATED.value: _has_unlocated(row.get(COL_AUGMENTED_ENTITIES)),
    }
    return {"text": text, "metrics": metrics}


def _rewrite_entries(
    rows: _Rows,
    produce: Callable[[], None] | None,
    owner: Callable[[Any], Datum],
    passthrough_rows: pd.DataFrame,
) -> dict[Datum, dict[str, object] | RewriteUnavailable]:
    """Each row's ``rewrite`` entry by its target (``owner`` of its row order): run ``produce`` (``None`` when no row
    takes the model route) and give the final candidate of each row in ``rows.frame``, and the unchanged text of each
    passthrough row."""
    if produce is not None:
        produce()
        # After a partial repair the frame is passing rows then repaired rows: key on the row order, not position.
        rows.frame = rows.frame.sort_values(ROW_ORDER_COL).reset_index(drop=True)
    entries = {owner(record[ROW_ORDER_COL]): _rewrite_entry(record) for record in rows.frame.to_dict("records")}
    for record in passthrough_rows.to_dict("records"):
        target = owner(record[ROW_ORDER_COL])
        entries[target] = _rewrite_entry(
            {
                COL_REWRITTEN_TEXT: target.text,
                COL_SENSITIVITY_DISPOSITION: {"sensitivity_disposition": []},
                COL_AUGMENTED_ENTITIES: record.get(COL_AUGMENTED_ENTITIES),
                **_PASSTHROUGH_DEFAULTS,
            }
        )
    return entries


def _set(flag: object) -> bool:
    return not no_response(flag) and bool(flag)


def _leftover_metrics(row: Mapping[str, object]) -> dict[str, bool | str | None]:
    """The leftover metrics of one record, from ``rewrite_leftovers``: ``replacements_applied``, no value the policy
    replaces is over the bound in the rewritten text (``None`` when the disposition is unavailable), with
    ``replacements_applied_cause`` naming each value over it; and ``undetected_value_kept``, the rewritten text holds
    such a value that the source also holds outside the detected spans."""
    leftovers = rewrite_leftovers(
        row.get(COL_TEXT), row.get(COL_FINAL_ENTITIES), row[COL_REWRITTEN_TEXT], row.get(COL_SENSITIVITY_DISPOSITION)
    )
    over = [x for x in leftovers or () if x.over_bound]
    return {
        "replacements_applied": None if leftovers is None else not over,
        "replacements_applied_cause": format_cause(over),
        "undetected_value_kept": any(x.undetected_kept for x in leftovers or ()),
    }


def rewrite_leftovers(
    source: object, final_entities: object, rewritten: object, disposition: object
) -> tuple[Leftover, ...] | None:
    """``count_values`` for one Rewrite record: the values the policy replaces (non-latent disposition entries
    suggesting ``replace``) in the rewritten text, bounded by the source text and its detected spans; ``None`` when
    the disposition is unavailable. When no value has a position (no usable detected span is the value or holds one of
    its matches), every occurrence counts as detected (``undetected_spans`` is empty, though no detected span holds
    the matches), so any occurrence in the rewritten text is over the bound."""
    payload = normalize_payload(disposition)
    if isinstance(payload, dict) and payload.get("sensitivity_disposition") == []:
        return ()  # no detected entities: nothing is replaced
    try:
        entries = parse_sensitivity_disposition(payload).sensitivity_disposition
    except (ValueError, TypeError):
        return None
    values = [e.entity_value for e in entries if e.protection_method_suggestion == "replace" and e.source != "latent"]
    source = source if isinstance(source, str) else ""
    try:
        entities = entity_spans(source, EntitiesSchema.from_raw(final_entities).entities)
    except (ValueError, TypeError):
        entities = []
    leftovers = count_values(source, entities, str(rewritten), values, mode=MatchMode.FOLDED)
    if any(x.position is not None for x in leftovers):
        return leftovers
    return tuple(replace(x, undetected_spans=Spans()) for x in leftovers)


def _unavailable(value: Any) -> bool:
    # Kept apart from ``cells.is_missing`` on purpose: a metric equal to ``pd.NA`` is not treated as unavailable here.
    return value is None or (isinstance(value, float) and value != value)


def _high_leak(metrics: dict[str, Any]) -> bool | None:
    value = metrics["any_high_leaked"]
    return None if _unavailable(value) else not bool(value)


def _replacements_applied(metrics: dict[str, Any]) -> bool | None:
    value = metrics["replacements_applied"]
    return None if _unavailable(value) else bool(value)


def _leakage_within(metrics: dict[str, Any], limit: float | None) -> bool | None:
    value = metrics["leakage_mass"]
    return None if _unavailable(value) else limit is None or float(value) <= limit


def _privacy_coverage(metrics: dict[str, Any]) -> bool | None:
    return None if metrics.get("privacy_items_omitted") else True


# The cause a check that could not assess states; ``metric_unavailable`` for the others.
_MISSING_CAUSE = {
    "replacements_applied": "replacement_policy_unavailable",
    "privacy_coverage": "privacy_items_omitted",
}


def _final_checks(evaluation: EvaluationCriteria) -> tuple[Operation, ...]:
    """The privacy criteria over the final candidate's metrics, one model-free verifier per check. A failed check
    states the metric ``<check>_cause`` when the metrics carry one. ``privacy_coverage`` cannot assess a candidate
    whose final privacy evaluation left a question unanswered (cause ``privacy_items_omitted``)."""
    limit = evaluation.flag_leakage_above
    predicates: dict[str, Callable[[dict[str, Any]], bool | None]] = {
        "high_leak": _high_leak,
        "replacements_applied": _replacements_applied,
        "leakage_within_threshold": lambda metrics: _leakage_within(metrics, limit),
        "privacy_coverage": _privacy_coverage,
    }

    def verifier(check: str, predicate: Callable[[dict[str, Any]], bool | None]) -> Operation:
        def check_metrics(metrics: dict[str, Any], assess: Assessor) -> Assessment:
            satisfied = predicate(metrics)
            missing = _MISSING_CAUSE.get(check, "metric_unavailable")
            if satisfied is None:
                return assess(None, missing)
            return assess(satisfied, "" if satisfied else str(metrics.get(f"{check}_cause", "")))

        inputs = {"metrics": REWRITE_METRICS, "assess": ASSESSOR}
        return Operation.verifier(f"assess-{check}", check_metrics, inputs, checks=(check,), subject=("metrics",))

    return tuple(verifier(check, predicate) for check, predicate in predicates.items())


def _protect_rewrite(
    graph: ProtectionGraph,
    rewrite: Callable[[tuple[Datum, ...]], list[dict[str, object] | RewriteUnavailable | None]],
    evaluation: EvaluationCriteria,
    *leading: Operation,
) -> ProtectionResult:
    """Run ``leading``, the ``rewrite`` operation and the final checks over ``graph``; raise a non-verifier error,
    then a cancellation."""
    checks = _final_checks(evaluation)
    operations = (
        *leading,
        Operation.phase_scoped(
            "rewrite", rewrite, {"target": DATUM}, {"text": TEXT, "metrics": REWRITE_METRICS}, Requests.opaque()
        ),
        *checks,
    )
    workflow = Workflow("rewrite", operations, requires=tuple(op.checks[0] for op in checks))
    limits = Limits(
        max_operations=len(operations),
        max_targets=len(graph.targets),
        max_mentions=sum(len(d.text) for d in graph.targets),
        max_context_items=0,
    )
    return run_invocation(graph, workflow, limits, tolerate=(RewriteUnavailable,))


def _flag_review(
    frame: pd.DataFrame, result: ProtectionResult, target_of: Mapping[int, Datum], evaluation: EvaluationCriteria
) -> None:
    """Assign ``needs_human_review``: the row's target outcome is not qualified, its rewritten text keeps a replaced
    value that the source also holds outside the detected spans (``undetected_value_kept``) or a placeholder of its
    replacement map (``placeholder_in_text``), or its utility is unavailable or below the flag."""
    floor = evaluation.flag_utility_below
    review = [
        _needs_review(result, target_of[record[ROW_ORDER_COL]])
        or _unavailable(record.get(COL_UTILITY_SCORE))
        or (floor is not None and float(record[COL_UTILITY_SCORE]) < floor)
        for record in frame.to_dict("records")
    ]
    # The combined finalizer's column keeps its dtype under the overwrite.
    dtype = frame[COL_NEEDS_HUMAN_REVIEW].dtype if COL_NEEDS_HUMAN_REVIEW in frame.columns else bool
    frame[COL_NEEDS_HUMAN_REVIEW] = pd.Series(review, index=frame.index, dtype=dtype)


# A failed ``replacements_applied`` check is withheld like a privacy check: the output keeps a value the row was told
# to replace beyond the bound. A check that could not assess (no usable disposition) is not withheld here.
_PRIVACY_CHECKS = frozenset({"high_leak", "leakage_within_threshold", "replacements_applied"})
# Rewrite's runners take no detector kind: Rewrite releases a missed repeat for both kinds.
_REWRITE_REPEATS = missed_repeat("rewrite")


def _withhold(frame: pd.DataFrame, result: ProtectionResult, target_of: Mapping[int, Datum]) -> None:
    """Null the rewritten text of rows whose final candidate is not released, after the final checks and the summary.

    A row is withheld when its privacy evaluation had no usable response (no privacy verdict), its final candidate
    fails a privacy check or ``replacements_applied``, repaired or not (whether the repair loop ran out of rounds, the
    preset does not send the row to repair, or ``max_repair_iterations`` is 0), or its final privacy evaluation left a
    question unanswered (``privacy_coverage`` could not assess). An omission in an earlier round does not count
    against a repaired candidate whose own evaluation is complete. Rows whose text is already null are left alone (see
    ``_withhold_rewritten_text`` on null columns).
    """
    unassessed = (
        frame[COL_PRIVACY_QA_REANSWER].map(no_response).astype(bool)
        if COL_PRIVACY_QA_REANSWER in frame.columns
        else pd.Series(False, index=frame.index)
    )
    not_released = [
        any(
            (reason.code == "failed" and reason.check in _PRIVACY_CHECKS)
            or (reason.code == "could_not_assess" and reason.check == "privacy_coverage")
            for reason in result.outcome(target_of[record[ROW_ORDER_COL]]).reasons
        )
        for record in frame.to_dict("records")
    ]
    withheld = (unassessed | pd.Series(not_released, index=frame.index, dtype=bool)) & frame[COL_REWRITTEN_TEXT].notna()
    if withheld.any():
        frame.loc[withheld, COL_REWRITTEN_TEXT] = None


def _finish_rows(
    frame: pd.DataFrame, result: ProtectionResult, target_of: Mapping[int, Datum], evaluation: EvaluationCriteria
) -> None:
    """Flag, summarize and withhold the model-route rows after the final checks: ``_flag_review``, the kept-row
    summary, ``_withhold``, then a withheld or missing text as ``None``."""
    _flag_review(frame, result, target_of, evaluation)
    warn_kept_without_response(frame)
    _withhold(frame, result, target_of)
    _none_for_missing_text(frame)


def _none_for_missing_text(frame: pd.DataFrame) -> None:
    """Give a withheld or missing rewritten text as ``None`` in both modes.

    Combined mode's column has a string dtype, which stores ``None`` as ``pd.NA``; an object column keeps ``None``.
    """
    column = frame[COL_REWRITTEN_TEXT]
    if column.isna().any():
        frame[COL_REWRITTEN_TEXT] = column.astype(object).where(column.notna(), None)


def _named_step(outcome: TargetOutcome) -> TargetOutcome:
    """``outcome`` with its ``raised`` reason replaced by the failed step, when ``rewrite`` returned a
    ``RewriteUnavailable`` for the row; any other error keeps ``raised``."""
    error = outcome.error
    if not isinstance(error, RewriteUnavailable) or outcome.reason != FailureReason.RAISED:
        return outcome
    return replace(outcome, reasons=(*outcome.reasons[:-1], replace(outcome.reasons[-1], code=error.reason)))


def _unavailable_if(outcome: TargetOutcome, withheld: bool) -> TargetOutcome:
    """``outcome`` with ``available`` False when the row's rewritten text was withheld after the final checks."""
    return replace(outcome, available=False) if withheld and outcome.available else outcome


def _needs_review(result: ProtectionResult, target: Datum) -> bool:
    metrics = result.value(target, "metrics") or {}
    flagged = (bool(metrics.get(flag)) for flag in ReviewFlag)
    return result.outcome(target).qualification != "met" or any(flagged)


def _rewrite_lowered(
    entity_rows: pd.DataFrame,
    passthrough_rows: pd.DataFrame,
    rows: _Rows,
    produce: Callable[[], None],
    evaluation: EvaluationCriteria,
) -> RewriteResult:
    """Run ``produce`` (the frame stages, leaving the final candidates in ``rows.frame``) as the ``rewrite`` operation.

    One target per entity row. The final checks qualify each target from its final evaluation, and
    ``_flag_review`` sets ``needs_human_review`` from that outcome and the row's utility.
    """
    graph = rows_as_graph(entity_rows[COL_TEXT])
    order = list(entity_rows[ROW_ORDER_COL])
    target_of = dict(zip(order, graph.targets))

    no_passthrough_rows = entity_rows.iloc[0:0]  # this path merges the passthrough rows after the graph

    def rewrite(target: tuple[Datum, ...]) -> list[dict[str, object] | RewriteUnavailable | None]:
        entries = _rewrite_entries(rows, produce, target_of.__getitem__, no_passthrough_rows)
        return [entries.get(datum) for datum in target]

    result = _protect_rewrite(graph, rewrite, evaluation)
    frame = rows.frame
    _finish_rows(frame, result, target_of, evaluation)
    _apply_passthrough_defaults(passthrough_rows)
    return RewriteResult(
        dataframe=merge_and_reorder(frame, passthrough_rows),
        failed_records=rows.failed,
        source_positions=tuple(sorted([*frame[ROW_ORDER_COL], *passthrough_rows[ROW_ORDER_COL]])),
    )


# ---------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------


class RewriteWorkflow:
    """Top-level orchestrator for the rewrite pipeline.

    Chains all sub-workflows in order: domain classification, entity
    classification, sensitivity disposition, QA generation, rewrite
    generation, and the evaluate-repair loop. The final judge runs
    separately via evaluate().
    """

    _stage = "RewriteWorkflow.run"  # the measurement stage name

    def __init__(self, adapter: NddAdapter) -> None:
        self._adapter = adapter
        self._domain_wf = DomainClassificationWorkflow()
        self._entity_classification_wf = EntityClassificationWorkflow()
        self._disposition_wf = SensitivityDispositionWorkflow()
        self._qa_wf = QAGenerationWorkflow()
        self._rewrite_gen_wf = RewriteGenerationWorkflow()
        self._evaluate_wf = EvaluateWorkflow(adapter)
        self._repair_wf = RepairWorkflow(adapter)
        self._judge_wf = FinalJudgeWorkflow()
        self._detection_judge_wf = DetectionJudgeWorkflow(adapter)

    def run(
        self,
        dataframe: pd.DataFrame,
        *,
        model_configs: list[ModelConfig],
        selected_models: RewriteModelSelection,
        replace_model_selection: ReplaceModelSelection,
        privacy_goal: PrivacyGoal,
        evaluation: EvaluationCriteria,
        data_summary: str | None = None,
        preview_num_records: int | None = None,
        strict_entity_protection: bool = False,
        instructions: str | None = None,
    ) -> RewriteResult:
        with stage_timer(self._stage, input_row_count=len(dataframe)) as measurement:
            entity_rows, passthrough_rows = _split_rewrite_rows(dataframe)
            measurement.update(
                entity_row_count=len(entity_rows),
                passthrough_row_count=len(passthrough_rows),
            )

            # Fast path: no explicit or latent entities anywhere
            if entity_rows.empty:
                _apply_passthrough_defaults(passthrough_rows)
                result = RewriteResult(
                    dataframe=merge_and_reorder(passthrough_rows),
                    failed_records=[],
                    source_positions=tuple(sorted(passthrough_rows[ROW_ORDER_COL])),
                )
                measurement.update(output_row_count=len(result.dataframe), failed_record_count=0)
                return result

            rows = _Rows(entity_rows)
            produce = self._produce(
                rows,
                model_configs=model_configs,
                selected_models=selected_models,
                replace_model_selection=replace_model_selection,
                privacy_goal=privacy_goal,
                evaluation=evaluation,
                data_summary=data_summary,
                preview_num_records=preview_num_records,
                strict_entity_protection=strict_entity_protection,
                instructions=instructions,
            )
            result = _rewrite_lowered(entity_rows, passthrough_rows, rows, produce, evaluation)
            measurement.update(
                output_row_count=len(result.dataframe),
                failed_record_count=len(result.failed_records),
            )
            return result

    def run_with_detection(
        self, dataframe: pd.DataFrame, *, detect: Callable[[pd.DataFrame], DetectionFrame], **options: Any
    ) -> RewriteResult:
        """Detect entities with ``detect`` and rewrite as one graph invocation; ``options`` are ``run``'s keywords."""
        return self._run_detected(dataframe, detect, self._stage, options)

    def _run_detected(
        self,
        dataframe: pd.DataFrame,
        detect: Callable[[pd.DataFrame], DetectionFrame],
        stage: str,
        options: dict[str, Any],
    ) -> RewriteResult:
        """Run ``detect``, then ``rewrite`` and the final checks over every input row as one invocation.

        ``rewrite`` splits the detection frame with ``routes_to_rewrite``: rows with neither an explicit nor a latent
        entity take the passthrough defaults and the rest go through ``_produce``, the stages ``run`` uses. A row the
        detector drops, or whose mentions the graph rejects, fails at ``detect`` and is absent from the output.
        ``stage`` names the measurement.
        """
        started = time.perf_counter()
        evaluation = options["evaluation"]
        graph = rows_as_graph(dataframe[COL_TEXT])
        state = DetectState()
        detect_op = detect_step(dataframe, detect, state, repeats=_REWRITE_REPEATS)
        rows = _Rows(pd.DataFrame())
        parts: list[tuple[pd.DataFrame, pd.DataFrame]] = []

        def split(keep: set[Datum]) -> tuple[pd.DataFrame, pd.DataFrame]:
            if not parts:  # only rows whose target reached ``rewrite``: a target that failed ``detect`` is dropped
                parts.append(_split_detection(state.detection, keep))
                rows.frame = parts[0][0]
            return parts[0]

        def rewrite(target: tuple[Datum, ...]) -> list[dict[str, object] | RewriteUnavailable | None]:
            entity_rows, passthrough_rows = split(set(target))
            produce = None if entity_rows.empty else self._produce(rows, **options)
            entries = _rewrite_entries(rows, produce, state.detection.owners.__getitem__, passthrough_rows)
            return [entries.get(datum) for datum in target]

        result = _protect_rewrite(graph, rewrite, evaluation, detect_op)
        call_on_empty_input(graph, detect_op)
        normalized, detection_elapsed = state.detection, state.elapsed[0]
        detection = normalized.frame
        entity_rows, passthrough_rows = split(set())  # empty only if ``rewrite`` never ran
        rejected = {a.target: a.reason for a in result.attempts if a.operation == "detect" and a.status == "failed"}
        rows.failed.extend(
            FailedRecord(row.record_id, FailureStep.DETECT, rejected[datum])
            for datum, row in zip(normalized.owners, normalized.rows)
            if datum in rejected and rejected[datum] != FailureReason.MISSING_OUTPUT
        )
        _apply_passthrough_defaults(passthrough_rows)
        frame = rows.frame
        if entity_rows.empty:
            output = merge_and_reorder(passthrough_rows)
        else:
            target_of = dict(enumerate(normalized.owners))
            _finish_rows(frame, result, target_of, evaluation)
            output = merge_and_reorder(frame, passthrough_rows)
        record_stage(
            stage,
            elapsed_sec=time.perf_counter() - started - detection_elapsed,  # detection records its own stage
            input_row_count=len(detection.dataframe),
            entity_row_count=len(entity_rows),
            passthrough_row_count=len(passthrough_rows),
            output_row_count=len(output),
            failed_record_count=len(rows.failed),
        )
        positions = tuple(sorted([*frame[ROW_ORDER_COL], *passthrough_rows[ROW_ORDER_COL]]))
        withheld = set() if entity_rows.empty else set(frame.loc[frame[COL_REWRITTEN_TEXT].isna(), ROW_ORDER_COL])
        outcomes = tuple(
            with_unlocated_advisory(
                _unavailable_if(_named_step(result.outcome(normalized.owners[order])), order in withheld),
                normalized.rows[order],
            )
            for order in positions
        )
        failed = [*state.failures, *rows.failed]
        return RewriteResult(output, failed, positions, detection, detection_elapsed, outcomes)

    def _produce(
        self,
        rows: _Rows,
        *,
        model_configs: list[ModelConfig],
        selected_models: RewriteModelSelection,
        replace_model_selection: ReplaceModelSelection,
        privacy_goal: PrivacyGoal,
        evaluation: EvaluationCriteria,
        data_summary: str | None = None,
        preview_num_records: int | None = None,
        strict_entity_protection: bool = False,
        instructions: str | None = None,
    ) -> Callable[[], None]:
        """The frame stages over ``rows``: label classification, replacement map, pipeline, then the evaluate-repair
        loop."""

        def classify() -> None:
            self._entity_classification_wf.classify_rows(
                rows.frame, adapter=self._adapter, model_configs=model_configs, selected_models=selected_models
            )

        stages = [
            ("label-classification", classify),
            ("replacement-map", lambda: self._replacement_map(rows, model_configs, replace_model_selection)),
            (
                "pipeline",
                lambda: self._pipeline(
                    rows,
                    model_configs=model_configs,
                    selected_models=selected_models,
                    privacy_goal=privacy_goal,
                    data_summary=data_summary,
                    preview_num_records=preview_num_records,
                    strict_entity_protection=strict_entity_protection,
                    instructions=instructions,
                ),
            ),
            *self._evaluate_repair_stages(
                rows,
                model_configs=model_configs,
                selected_models=selected_models,
                privacy_goal=privacy_goal,
                evaluation=evaluation,
                preview_num_records=preview_num_records,
                instructions=instructions,
            ),
        ]

        def produce() -> None:
            for _, stage in stages:
                stage()

        return produce

    # --- Step 1: replacement map (needs only detection output) ---
    def _replacement_map(
        self, rows: _Rows, model_configs: list[ModelConfig], replace_model_selection: ReplaceModelSelection
    ) -> None:
        replace_result = LlmReplaceWorkflow(adapter=self._adapter).generate_map_only(
            rows.frame,
            model_configs=model_configs,
            selected_models=replace_model_selection,
        )
        rows.frame = _join_new_columns(
            rows.frame, replace_result.dataframe, source_positions=replace_result.source_positions
        )
        rows.failed.extend(replace_result.failed_records)

    # --- Step 2: domain, disposition, QA, rewrite (single adapter call) ---
    def _pipeline(
        self,
        rows: _Rows,
        *,
        model_configs: list[ModelConfig],
        selected_models: RewriteModelSelection,
        privacy_goal: PrivacyGoal,
        data_summary: str | None,
        preview_num_records: int | None,
        strict_entity_protection: bool,
        instructions: str | None = None,
    ) -> None:
        pipeline_columns = [
            *self._domain_wf.columns(selected_models=selected_models, data_summary=data_summary),
            *self._disposition_wf.columns(
                selected_models=selected_models,
                privacy_goal=privacy_goal,
                data_summary=data_summary,
                strict_entity_protection=strict_entity_protection,
            ),
            *self._qa_wf.columns(selected_models=selected_models),
            *self._rewrite_gen_wf.columns(
                selected_models=selected_models,
                privacy_goal=privacy_goal,
                data_summary=data_summary,
                instructions=instructions,
            ),
        ]
        pipeline_result, _ = run_columns(
            self._adapter,
            rows.frame,
            pipeline_columns,
            model_configs=model_configs,
            workflow_name="rewrite-pipeline",
            preview_num_records=preview_num_records,
        )
        rows.frame = _join_new_columns(
            rows.frame, pipeline_result.dataframe, source_positions=pipeline_result.source_positions
        )
        rows.failed.extend(pipeline_result.failed_records)

    # ---------------------------------------------------------------------------
    # Evaluate-repair loop
    # ---------------------------------------------------------------------------

    def _evaluate_repair_stages(
        self,
        rows: _Rows,
        *,
        model_configs: list[ModelConfig],
        selected_models: RewriteModelSelection,
        privacy_goal: PrivacyGoal,
        evaluation: EvaluationCriteria,
        preview_num_records: int | None,
        instructions: str | None = None,
    ) -> list[tuple[str, Callable[[], None]]]:
        """The initial evaluate, then one repair and one re-evaluate per allowed iteration, then the null-dtype guard.

        Every iteration is a stage that does nothing once no row needs repair, so the loop runs at most
        ``max_repair_iterations`` repairs and the initial evaluate runs even when that is 0.
        """
        eval_columns = self._evaluate_wf.columns(selected_models=selected_models, evaluation=evaluation)
        repair_columns = self._repair_wf.columns(
            selected_models=selected_models,
            privacy_goal=privacy_goal,
            effective_threshold=evaluation.repair_threshold,
            instructions=instructions,
        )

        def run_and_join(df: pd.DataFrame, columns: list, name: str, *, overwrite: bool = False) -> pd.DataFrame:
            result, seed_cols = run_columns(
                self._adapter,
                df,
                columns,
                model_configs=model_configs,
                workflow_name=name,
                preview_num_records=preview_num_records,
            )
            rows.failed.extend(result.failed_records)
            return _join_new_columns(
                df, result.dataframe, overwrite=overwrite, seed_cols=seed_cols, source_positions=result.source_positions
            )

        def evaluate(df: pd.DataFrame, iteration: int) -> pd.DataFrame:
            df = run_and_join(df, eval_columns, f"rewrite-evaluate-{iteration}", overwrite=True)
            _normalize_evaluation_payloads(df)
            mark_evaluation_unavailable(df)  # the next round overwrites this round's columns
            return df

        def initial_evaluate() -> None:
            if COL_REPAIR_ITERATIONS not in rows.frame.columns:
                rows.frame[COL_REPAIR_ITERATIONS] = 0
            rows.frame = evaluate(rows.frame, 0)
            _withhold_rewritten_text(rows.frame)

        def repair(iteration: int) -> None:
            if rows.converged:
                return
            df = rows.frame
            needs_repair_mask = df[COL_NEEDS_REPAIR].apply(bool)
            if not needs_repair_mask.any():
                logger.info("Evaluate-repair loop: all rows pass at iteration %d", iteration)
                rows.converged = True
                return
            rows.failing, rows.passing = df[needs_repair_mask].copy(), df[~needs_repair_mask].copy()
            logger.info(
                "Evaluate-repair loop iteration %d: %d/%d rows need repair",
                iteration,
                len(rows.failing),
                len(df),
            )
            # Repair failing rows only
            repaired = run_and_join(rows.failing, repair_columns, f"rewrite-repair-{iteration}", overwrite=True)
            if COL_REWRITTEN_TEXT_NEXT in repaired.columns:
                repaired[COL_REWRITTEN_TEXT] = repaired[COL_REWRITTEN_TEXT_NEXT]
            repaired[COL_REPAIR_ITERATIONS] = repaired[COL_REPAIR_ITERATIONS].apply(lambda x: int(x) + 1)
            rows.failing = repaired

        def reevaluate(iteration: int) -> None:
            if rows.converged:
                return
            # Re-evaluate only repaired rows (passing rows' metrics are unchanged)
            rows.frame = pd.concat([rows.passing, evaluate(rows.failing, iteration + 1)], ignore_index=True)

        stages: list[tuple[str, Callable[[], None]]] = [("evaluate-0", initial_evaluate)]
        for iteration in range(evaluation.max_repair_iterations):
            stages.append((f"repair-{iteration}", lambda i=iteration: repair(i)))
            stages.append((f"evaluate-{iteration + 1}", lambda i=iteration: reevaluate(i)))
        stages.append(("withhold-rewritten-text", lambda: _withhold_rewritten_text(rows.frame)))
        return stages

    def _run_final_judge(
        self,
        df: pd.DataFrame,
        *,
        model_configs: list[ModelConfig],
        selected_models: EvaluateModelSelection,
        privacy_goal: PrivacyGoal,
        preview_num_records: int | None,
    ) -> tuple[pd.DataFrame, list[FailedRecord]]:
        try:
            judge_columns = self._judge_wf.columns(
                selected_models=selected_models,
                privacy_goal=privacy_goal,
            )
            effective_preview = min(preview_num_records, len(df)) if preview_num_records is not None else None
            judge_result, _ = run_columns(
                self._adapter,
                df,
                judge_columns,
                model_configs=model_configs,
                workflow_name="rewrite-final-judge",
                preview_num_records=effective_preview,
            )
            df = _join_preserving(
                df,
                judge_result.dataframe,
                {COL_JUDGE_EVALUATION: None},
                source_positions=judge_result.source_positions,
            )
            return df, judge_result.failed_records
        except Exception as exc:
            logger.warning(
                "Rewrite final judge failed (%s); judge_evaluation is unavailable for %d row(s).",
                type(exc).__name__,
                len(df),
            )
            df[COL_JUDGE_EVALUATION] = None
            return df, []

    # ---------------------------------------------------------------------------
    # Evaluate (detection judge + final judge)
    # ---------------------------------------------------------------------------

    def evaluate(
        self,
        df: pd.DataFrame,
        *,
        model_configs: list[ModelConfig],
        selected_models: EvaluateModelSelection,
        privacy_goal: PrivacyGoal,
        preview_num_records: int | None = None,
        compute_detection_validity: bool = False,
    ) -> RewriteResult:
        """Run detection validity judge and holistic judge on a completed rewrite result.

        Takes the trace dataframe from a prior run() / preview() and appends
        COL_JUDGE_EVALUATION, and optionally COL_DETECTION_VALID /
        COL_DETECTION_INVALID_ENTITIES when ``compute_detection_validity=True``.
        COL_NEEDS_HUMAN_REVIEW is not modified — it was set during run() based on
        objective metrics and judge scores do not influence it.
        """
        entity_rows, passthrough_rows = _split_rewrite_rows(df)

        passthrough_rows = passthrough_rows.copy()
        if compute_detection_validity:
            if not passthrough_rows.empty:
                logger.info(
                    "%d passthrough row(s) have no detected entities — detection_valid set to 1.0 (trivially valid).",
                    len(passthrough_rows),
                )
            passthrough_rows[COL_DETECTION_VALID] = 1.0
            passthrough_rows[COL_DETECTION_INVALID_ENTITIES] = [[] for _ in range(len(passthrough_rows))]
        passthrough_rows[COL_JUDGE_EVALUATION] = None

        if entity_rows.empty:
            combined = merge_and_reorder(passthrough_rows)
            return RewriteResult(dataframe=combined, failed_records=[])

        rows = _Rows(entity_rows)

        # --- Detection validity judge (opt-in) ---
        def detection_judge() -> None:
            # The judge reads explicit entities only: a latent-only row has none to judge and is trivially valid.
            explicit = rows.frame[COL_ENTITIES_BY_VALUE].map(_has_entities).astype(bool)
            latent_only = rows.frame[~explicit].copy()
            latent_only[COL_DETECTION_VALID] = 1.0
            latent_only[COL_DETECTION_INVALID_ENTITIES] = [[] for _ in range(len(latent_only))]
            judged = rows.frame[explicit]
            if judged.empty:
                rows.frame = latent_only
                return
            try:
                detection_result = self._detection_judge_wf.evaluate(
                    judged,
                    model_configs=model_configs,
                    selected_models=selected_models,
                    preview_num_records=preview_num_records,
                )
                judged = _join_preserving(
                    judged,
                    detection_result.dataframe,
                    defaults={COL_DETECTION_VALID: None, COL_DETECTION_INVALID_ENTITIES: None},
                    source_positions=detection_result.source_positions,
                )
                rows.failed.extend(detection_result.failed_records)
                # Convert bool all_valid → 0–1 fraction so detection validity sits on the
                # same scale as utility_score and leakage_mass in the rewrite scores section.
                judged[COL_DETECTION_VALID] = judged.apply(_detection_valid_fraction, axis=1)
            except Exception as exc:
                logger.warning(
                    "Detection validity judge failed (%s); detection_valid is unavailable for %d row(s).",
                    type(exc).__name__,
                    len(judged),
                )
                judged = judged.copy()
                judged[COL_DETECTION_VALID] = None
                judged[COL_DETECTION_INVALID_ENTITIES] = None
            if not latent_only.empty:
                judged = pd.concat([judged, latent_only]).sort_values(ROW_ORDER_COL).reset_index(drop=True)
            rows.frame = judged

        # --- Holistic judge (privacy / quality / style) ---
        def final_judge() -> None:
            rows.frame, judge_failed = self._run_final_judge(
                rows.frame,
                model_configs=model_configs,
                selected_models=selected_models,
                privacy_goal=privacy_goal,
                preview_num_records=preview_num_records,
            )
            rows.failed.extend(judge_failed)

        stages: list[tuple[str, Callable[[], None]]] = [("final-judge", final_judge)]
        if compute_detection_validity:
            stages.insert(0, ("detection-judge", detection_judge))
        raise_if_cancelled(run_stages("rewrite-evaluate", stages))

        combined = merge_and_reorder(rows.frame, passthrough_rows)
        return RewriteResult(dataframe=combined, failed_records=rows.failed)
